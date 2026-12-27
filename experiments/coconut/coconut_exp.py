"""Our own Coconut test (not from the paper): a tiny transformer trained from scratch on ProsQA-style graphs.

Methods (paper Sec. 4-5, Table 1 names):
  nocot      question -> ### answer
  cot        question -> path steps -> ### answer
  coconut    multi-stage curriculum: stage k replaces the first k steps by k continuous thoughts (c = 1),
             a thought = last hidden state fed back as the next input embedding
  pause      same curriculum, thoughts replaced by a learned <pause> token ("pause as thought")
  nocurr     coconut trained directly in the last stage ("w/o curriculum")
Runs under Colab (uploads each finished run to HF) or locally with --local.
"""
import json, math, os, random, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from prosqa_gen import TOK, VOCAB, dataset, question_tokens, step_tokens  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CFG = dict(n_layer=6, d=256, n_head=8, max_len=224, lr=3e-4, bs=128, epochs=50, stage_epochs=5, max_stage=6,
           n_train=17886, n_val=300, n_test=500, n_pool=300000)
QUICK = "--quick" in sys.argv
GPT2 = "--gpt2" in sys.argv
if GPT2: CFG.update(lr=1e-4, n_layer=12, d=768, micro=16)   # paper: lr 1e-4, batch 128 (Sec. 4.1)
if QUICK: CFG.update(n_train=512, n_val=64, n_test=64, epochs=4, stage_epochs=1, max_stage=2, n_layer=2, d=64)
PAD, BOT, EOT, ANS, EOS, PAUSE, SEMI = (TOK[t] for t in ["<pad>", "<bot>", "<eot>", "###", "<eos>", "<pause>", ";"])


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, mask, past=None):
        B, T, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        if past is not None: k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        s.kv = (k, v)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + s.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + s.mlp(s.ln2(x))


class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.emb, s.pos = nn.Embedding(len(VOCAB), c["d"]), nn.Embedding(c["max_len"], c["d"])
        s.blocks = nn.ModuleList(Block(c["d"], c["n_head"]) for _ in range(c["n_layer"]))
        s.lnf = nn.LayerNorm(c["d"])
        s.apply(lambda m: nn.init.normal_(m.weight, 0, .02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)

    def hidden(s, E, valid):
        """E: [B,T,d] input embeddings, valid: [B,T] bool (False = left padding). Returns last hidden states after
        the final norm (paper Sec. 3: these are what Coconut feeds back)."""
        B, T, _ = E.shape
        pos = (valid.long().cumsum(1) - 1).clamp(min=0)
        causal = torch.ones(T, T, dtype=torch.bool, device=E.device).tril()
        eye = torch.eye(T, dtype=torch.bool, device=E.device)
        mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]
        x = E + s.pos(pos)
        for b in s.blocks: x = b(x, mask)
        return s.lnf(x)

    def hidden_cached(s, En, valid, past, start):
        """hidden states for new positions start..start+Tn-1 given cached keys/values of positions < start
        (paper Sec. 3: a KV cache avoids recomputing the prefix for every continuous thought). Same result as hidden()."""
        B, Tn, _ = En.shape; L = start + Tn
        pos = (valid.long().cumsum(1) - 1).clamp(min=0)[:, start:L]
        qi = torch.arange(start, L, device=En.device)[:, None]; ki = torch.arange(L, device=En.device)[None]
        mask = ((ki <= qi)[None] & (valid[:, None, :L] | (ki == qi)[None]))[:, None]
        x = En + s.pos(pos); new = []
        for i, b in enumerate(s.blocks): x = b(x, mask, None if past is None else past[i]); new.append(b.kv)
        return s.lnf(x), new

    def logits(s, h): return h @ s.emb.weight.T


class GPT2Coconut(nn.Module):
    """Pre-trained GPT-2 (124M) as in the paper (Sec. 4.1). Puzzle symbols map to single GPT-2 tokens (concepts and
    entities -> short English words, ';' -> '.', '###' -> ' Answer'); <bot>, <eot>, <pause> are new embedding rows.
    Outputs are scored over the puzzle's symbol set (a simplification: the paper decodes over the full vocabulary)."""
    def __init__(s):
        super().__init__()
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        tk = GPT2TokenizerFast.from_pretrained("openai-community/gpt2"); s.lm = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
        n0 = len(tk); s.lm.resize_token_embeddings(n0 + 3, mean_resizing=True)
        voc = tk.get_vocab(); rng = random.Random(7)
        words = sorted(w for w in voc if w.startswith("\u0120") and w[1:].isalpha() and w[1:].islower() and 4 <= len(w) - 1 <= 7)
        cw = rng.sample(words, 80)
        nw = ["\u0120" + n for n in ("Alex", "Tom", "Sam", "Jack", "Anna", "Mary", "John", "Lisa", "Mark", "Paul")]
        m = {"<pad>": tk.eos_token_id, ";": voc["."], "?": voc["?"], "<bot>": n0, "<eot>": n0 + 1, "<pause>": n0 + 2,
             "###": voc["\u0120Answer"], "<eos>": tk.eos_token_id}
        for i in range(10): m[f"e{i}"] = voc[nw[i]]
        for i in range(80): m[f"c{i}"] = voc[cw[i]]
        s.register_buffer("MAP", torch.tensor([m[t] for t in VOCAB])); s.words = {t: tk.convert_ids_to_tokens(m[t]) for t in VOCAB}

    def emb(s, ids): return s.lm.transformer.wte(s.MAP[ids])

    def hidden(s, E, valid):
        pos = (valid.long().cumsum(1) - 1).clamp(min=0)
        return s.lm.transformer(inputs_embeds=E, attention_mask=valid.long(), position_ids=pos).last_hidden_state

    def hidden_cached(s, En, valid, past, start):
        L = start + En.shape[1]; pos = (valid.long().cumsum(1) - 1).clamp(min=0)[:, start:L]
        o = s.lm.transformer(inputs_embeds=En, attention_mask=valid[:, :L].long(), position_ids=pos, past_key_values=past, use_cache=True)
        return o.last_hidden_state, o.past_key_values

    def logits(s, h): return h @ s.lm.lm_head.weight[s.MAP].T      # only the puzzle symbols' rows


def n_thoughts(method, stage):
    return 0 if method in ("nocot", "cot") else stage


def build(exs, method, stage):
    """token rows: [left-padded question] [<bot> θ*k <eot>] [steps[k:]] ### A <eos>, all questions end at col P-1.
    returns ids, valid, labels (-100 = no loss), P (first column after the question), k"""
    k = n_thoughts(method, stage)
    qs = [[TOK[t] for t in question_tokens(e)] for e in exs]
    P = max(len(q) for q in qs)
    rows, labs = [], []
    for e, q in zip(exs, qs):
        steps = step_tokens(e)
        mid = [] if method in ("nocot", "cot") else [BOT] + [PAUSE] * k + [EOT]
        rest = [] if method == "nocot" else [TOK[t] for st in steps[min(k, len(steps)):] for t in st]
        tail = rest + [ANS, TOK[e["answer"]], EOS]
        row = [PAD] * (P - len(q)) + q + mid + tail
        lab = [-100] * (P + len(mid)) + tail
        rows.append(row); labs.append(lab)
    L = max(len(r) for r in rows)
    ids = torch.tensor([r + [PAD] * (L - len(r)) for r in rows])
    labels = torch.tensor([l + [-100] * (L - len(l)) for l in labs])
    valid = ids != PAD
    return ids.to(DEV), valid.to(DEV), labels.to(DEV), P, k


def forward_seq(model, ids, valid, P, k, method):
    """embeddings with k thoughts at columns P+1..P+k; coconut fills them one by one from the last hidden state"""
    E = model.emb(ids)
    if method in ("coconut", "nocurr") and k > 0:
        h, past = model.hidden_cached(E[:, :P + 1], valid, None, 0)     # question + <bot>
        Hs, last = [h], h[:, -1:]
        for j in range(k):                                              # thought j sits at column P+1+j
            h, past = model.hidden_cached(last.to(E.dtype), valid, past, P + 1 + j); Hs.append(h); last = h
        h, past = model.hidden_cached(E[:, P + 1 + k:], valid, past, P + 1 + k); Hs.append(h)
        return torch.cat(Hs, 1), E
    return model.hidden(E, valid), E


def stage_of(method, epoch):
    if method in ("nocot", "cot"): return 0
    if method == "nocurr": return CFG["max_stage"]
    return min(epoch // CFG["stage_epochs"], CFG["max_stage"])


@torch.no_grad()
def generate(model, exs, method, k, max_new=26):
    """greedy decoding; for latent methods: question <bot> + k thoughts + <eot>, then language.
    returns list of (generated token strings, n_generated incl. thoughts)"""
    model.eval()
    qs = [[TOK[t] for t in question_tokens(e)] for e in exs]
    P = max(len(q) for q in qs)
    pre = [[PAD] * (P - len(q)) + q for q in qs]
    lat = method not in ("nocot", "cot")
    if lat: pre = [r + [BOT] + [PAUSE] * k + [EOT] for r in pre]
    ids = torch.tensor(pre, device=DEV); valid = ids != PAD
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):       # KV-cached greedy decoding
        E = model.emb(ids)
        if method in ("coconut", "nocurr") and k > 0:
            h, past = model.hidden_cached(E[:, :P + 1], valid, None, 0); last = h[:, -1:]
            for j in range(k): h, past = model.hidden_cached(last.to(E.dtype), valid, past, P + 1 + j); last = h
            h, past = model.hidden_cached(E[:, P + 1 + k:], valid, past, P + 1 + k)
        else:
            h, past = model.hidden_cached(E, valid, None, 0)
        L = E.shape[1]; out = [[] for _ in exs]; done = torch.zeros(len(exs), dtype=torch.bool, device=DEV)
        for _ in range(max_new):
            nxt = model.logits(h[:, -1]).argmax(-1)
            for i, t in enumerate(nxt.tolist()):
                if not done[i]: out[i].append(VOCAB[t])
            done |= (nxt == EOS) | (nxt == PAD)          # GPT-2 maps <pad> and <eos> to the same token
            if done.all(): break
            valid = torch.cat([valid, torch.ones(len(exs), 1, dtype=torch.bool, device=DEV)], 1)
            h, past = model.hidden_cached(model.emb(nxt)[:, None].to(E.dtype), valid, past, L); L += 1
    return [(o, len(o) + (k if lat else 0)) for o in out]


def answer_of(toks):
    return toks[toks.index("###") + 1] if "###" in toks and toks.index("###") + 1 < len(toks) else None


def classify(e, toks, k):
    """paper Sec. 4.1 metric: correct_path / longer_path / hallucination / wrong_target / correct_label / incorrect_label"""
    body = toks[:toks.index("###")] if "###" in toks else toks
    ok = answer_of(toks) == e["answer"]
    steps = [s for s in " ".join(body).split(";") if s.strip()]
    if not steps: return "correct_label" if ok else "incorrect_label"
    ch = e["children"]; ent = e["entity"]
    edges = [s.split() for s in steps]
    if any(len(x) != 2 or x[1] not in ch.get(x[0], []) for x in edges): return "hallucination"
    if any(edges[i][1] != edges[i + 1][0] for i in range(len(edges) - 1)): return "hallucination"
    start = edges[0][0]
    # the language part must continue from a node k hops from the entity
    reach = {ent}
    for _ in range(k): reach = {c for n in reach for c in ch[n]}
    if start not in reach: return "hallucination"
    end = edges[-1][1]
    if end != e["answer"]: return "wrong_target"
    shortest = len(e["path"]) - 1
    return "correct_path" if k + len(edges) == shortest else "longer_path"


def evaluate(model, exs, method, k, bs=100):
    res = []
    for i in range(0, len(exs), bs):
        res += generate(model, exs[i:i + bs], method, k)
    acc = sum(answer_of(t) == e["answer"] for e, (t, _) in zip(exs, res)) / len(exs)
    ntok = sum(n for _, n in res) / len(res)
    cats = {}
    for e, (t, _) in zip(exs, res):
        c = classify(e, t, k); cats[c] = cats.get(c, 0) + 1
    return dict(acc=acc, ntok=ntok, cats={c: v / len(exs) for c, v in cats.items()}), res


@torch.no_grad()
def probe(model, exs, k):
    """paper Sec. 4.3: after k continuous thoughts + <eot>, the probability of each node as the first concept of
    the next language step = the model's implicit value of that node (Fig. 5-7). Frontier = nodes exactly k hops
    from the entity."""
    model.eval(); out = []
    for i in range(0, len(exs), 100):
        b = exs[i:i + 100]
        qs = [[TOK[t] for t in question_tokens(e)] for e in b]; P = max(len(q) for q in qs)
        ids = torch.tensor([[PAD] * (P - len(q)) + q + [BOT] + [PAUSE] * k + [EOT] for q in qs], device=DEV)
        valid = ids != PAD
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            h, _ = forward_seq(model, ids, valid, P, k, "coconut")
            pr = model.logits(h[:, -1]).float().softmax(-1).cpu()
        for e, p in zip(b, pr):
            fr = {e["entity"]}
            for _ in range(k): fr = {c for n in fr for c in e["children"][n]}
            vals = {n: float(p[TOK[n]]) for n in fr}
            out.append(dict(frontier=[dict(node=n, v=vals[n], good=e["nodes"][n]["good"], height=e["nodes"][n]["height"])
                                      for n in sorted(fr, key=lambda n: -vals[n])],
                            mass=sum(vals.values())))
    return out


def train(method, seed, tr, va, log):
    torch.manual_seed(seed); random.seed(seed)
    model = (GPT2Coconut() if GPT2 else GPT(CFG)).to(DEV)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    best, best_state, cur_stage, opt = -1, None, None, None
    final_stage = stage_of(method, 10 ** 6)
    base = "coconut" if method == "cocomix" else method   # cocomix = coconut + 30% earlier-stage data in the final stage (paper Sec. 5.1)
    t0 = time.time()
    for ep in range(CFG["epochs"]):
        st = stage_of(method, ep)
        if st != cur_stage:                       # paper: reset the optimizer when the stage switches
            opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.01); cur_stage = st
        model.train(); rng = random.Random(seed * 1000 + ep); o = (ep * CFG["n_train"]) % len(tr); idx = list(range(o, min(len(tr), o + CFG["n_train"]))); rng.shuffle(idx)
        tot = 0
        for b in range(0, len(idx), CFG["bs"]):
            exs = [tr[i] for i in idx[b:b + CFG["bs"]]]
            opt.zero_grad(set_to_none=True); mb = CFG.get("micro", CFG["bs"]); nm = math.ceil(len(exs) / mb); loss_sum = 0
            for u in range(0, len(exs), mb):                     # gradient accumulation: effective batch stays bs
                su = rng.randrange(final_stage) if method == "cocomix" and st == final_stage and rng.random() < .3 else st
                ids, valid, labels, P, k = build(exs[u:u + mb], base, su)
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    h, _ = forward_seq(model, ids, valid, P, k, base)
                    lg = model.logits(h[:, :-1]).float()
                    loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100) / nm
                scaler.scale(loss).backward(); loss_sum += loss.item()
            loss = torch.tensor(loss_sum)
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); tot += loss.item()
        msg = f"{method} s{seed} ep{ep} stage{st} loss {tot / max(1, len(idx) // CFG['bs']):.4f} {time.time() - t0:.0f}s"
        if st == final_stage and (ep >= CFG["epochs"] - CFG.get("val_last", 15) or QUICK):   # paper: best val checkpoint in the last stage
            r, _ = evaluate(model, va, base, n_thoughts(base, st), bs=100 if GPT2 else 250)
            msg += f" val {r['acc']:.3f}"
            if r["acc"] > best: best = r["acc"]; best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        log(msg)
    model.load_state_dict(best_state)
    return model, best, time.time() - t0


def _chunk(a):
    return dataset(a[0], a[1])


def pool(n):
    """n distinct training questions (seeded chunks, generated in parallel, cached). Each 'epoch' below is a fresh
    17,886-question slice of this pool, so the model cannot pass by memorising (v1 with one fixed 17,886 set did)."""
    import pickle, multiprocessing as mp
    fp = Path("sim/pool_%d.pkl" % n)
    if fp.exists(): return pickle.loads(fp.read_bytes())
    parts = [(min(5000, n - i), 1000 + i // 5000) for i in range(0, n, 5000)]
    with mp.Pool(max(1, (os.cpu_count() or 2) - 2)) as P: out = [e for c in P.map(_chunk, parts) for e in c]
    fp.parent.mkdir(exist_ok=True); fp.write_bytes(pickle.dumps(out)); return out


def main():
    local = "--local" in sys.argv
    for kv in [x for x in sys.argv if x.startswith("--set=")]:          # e.g. --set=n_train=8000
        k, v = kv[6:].split("="); CFG[k] = type(CFG[k])(v) if k in CFG else int(v)
    out = Path("out" if not local else ("sim/local" if QUICK else ("sim/runs_gpt2" if GPT2 else "sim/runs"))); out.mkdir(parents=True, exist_ok=True)
    api = None
    if not local:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"].strip()); REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"; PREF = "coconut/gpt2" if GPT2 else "coconut/exp1"
        try: have = {Path(f).name for f in api.list_repo_files(REPO, repo_type="model") if f.startswith(PREF + "/")}
        except Exception: have = set()
    else: have = {f.name for f in out.glob("run_*.json")} if not QUICK else set()
    log = lambda m: print(m, flush=True)
    va, te = dataset(CFG["n_val"], 2), dataset(CFG["n_test"], 3)
    tr = pool(CFG["n_pool"] if not QUICK else CFG["n_train"])
    log(f"data ready {len(tr)}/{len(va)}/{len(te)} device {DEV}")
    plan = [(m, s) for s in (0, 1, 2) for m in ("coconut", "cot", "nocot", "pause")] + [("nocurr", 0), ("cocomix", 0)]
    if QUICK: plan = [("coconut", 0), ("cot", 0), ("nocot", 0), ("pause", 0), ("nocurr", 0)]
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(","); plan = [(m, s) for m, s in plan if m in only]
    if "--epochs" in sys.argv: CFG["epochs"] = int(sys.argv[sys.argv.index("--epochs") + 1])
    if "--seed" in sys.argv:
        sd = int(sys.argv[sys.argv.index("--seed") + 1]); plan = [(m, s) for m, s in plan if s == sd]
    for m, s in plan:
        fn = f"run_{m}_s{s}.json"
        if fn in have: log(f"skip {fn} (on HF)"); continue
        model, bestv, secs = train(m, s, tr, va, log)
        k = n_thoughts(m, stage_of(m, 10 ** 6)); mb_ = "coconut" if m == "cocomix" else m
        r, res = evaluate(model, te, mb_, k, bs=100 if GPT2 else 250)
        rec = dict(method=m, seed=s, val=bestv, secs=secs, cfg=CFG, test=r,
                   samples=[dict(i=i, out=" ".join(res[i][0])) for i in range(40)])
        if m in ("coconut", "cocomix") and s == 0 or m == "nocurr":
            rec["by_k"] = {kk: evaluate(model, te, mb_, kk)[0] for kk in range(0, CFG["max_stage"] + 1)}
        if m in ("coconut", "cocomix") and s == 0:
            rec["probe"] = {kk: probe(model, te, kk) for kk in (1, 2)}
            rec["test_graphs"] = [dict(edges=e["edges"], entity=e["entity"], opts=e["opts"], answer=e["answer"], path=e["path"],
                                       nodes=e["nodes"]) for e in te[:60]]
            rec["samples_k"] = {kk: [" ".join(t) for t, _ in evaluate(model, te[:60], mb_, kk)[1]] for kk in range(0, CFG["max_stage"] + 1)}
            torch.save(model.state_dict(), out / f"model_{m}_s{s}.pt")
        if m == "cot" and s == 0:
            rec["test_graphs"] = [dict(edges=e["edges"], entity=e["entity"], opts=e["opts"], answer=e["answer"], path=e["path"]) for e in te[:60]]
            rec["samples"] = [dict(i=i, out=" ".join(res[i][0])) for i in range(60)]
        (out / fn).write_text(json.dumps(rec))
        log(f"RESULT {m} s{s} acc {r['acc']:.3f} ntok {r['ntok']:.1f} val {bestv:.3f} {secs:.0f}s cats {json.dumps(r['cats'])}")
        if api: api.upload_file(path_or_fileobj=str(out / fn), path_in_repo=f"{PREF}/{fn}", repo_id=REPO, repo_type="model"); log(f"uploaded {fn}")
    log("UPLOADED_ALL")


if __name__ == "__main__":
    main()
