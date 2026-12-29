"""A Neural Conversational Model episode: our own small replication (runs on a Colab GPU).
Data: Cornell Movie-Dialogs Corpus (movie scripts, like the paper's OpenSubtitles but small). Each line is the context, the
next line in the same conversation is the reply. Split by movie (no movie in both train and validation).
Models, all scored as perplexity on the same validation replies, same 20K vocabulary, <unk> and <eos> counted:
  A. interpolated Kneser-Ney 3-gram on replies (no context)
  B. LSTM language model on replies only (no context): same decoder as C
  C. seq2seq LSTM (encoder reads the previous line, decoder writes the reply), like the paper
Probes on C: the paper's own questions (greedy and beam 5), persona consistency (4 paraphrases x 8 questions),
generic-reply rate on 1,000 validation contexts (model vs the real replies), and encoder "thought vectors" (PCA 3-D).
Output lines: CURVE / PROBE / SUMMARY; result json uploaded to YOUR_HF_USERNAME/YOUR_PRIVATE_REPO ncm-exp/result.json.
usage: python ncm_exp.py [--selftest]"""
import collections, json, math, os, random, re, subprocess, sys, time
SELF = "--selftest" in sys.argv
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
MAXLEN, VOCAB, TRAIN_MIN = 20, 20000, float(os.environ.get("TRAIN_MIN", "34"))

# ---------------- data ----------------
def tokenize(s):
    s = s.lower().replace("\u0092", "'").replace("`", "'")
    s = re.sub(r"<[^>]+>", " ", s)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|'[a-z]+|[.,!?;:\-]", s)
_CACHE = {}
def load_cornell():
    if 'c' in _CACHE: return _CACHE['c']
    import io, urllib.request, zipfile
    url = "https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip"
    log("download", url); z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))
    name = lambda n: next(x for x in z.namelist() if x.endswith(n) and "__MACOSX" not in x)
    lines = {}
    for l in z.read(name("movie_lines.txt")).decode("iso-8859-1").splitlines():
        p = l.split(" +++$+++ ")
        if len(p) == 5: lines[p[0]] = (p[2], p[4])
    convs = []
    for l in z.read(name("movie_conversations.txt")).decode("iso-8859-1").splitlines():
        p = l.split(" +++$+++ ")
        if len(p) == 4: convs.append((p[2], [i for i in re.findall(r"L\d+", p[3]) if i in lines]))
    _CACHE['c'] = (lines, convs); return lines, convs
def pairs_from(lines, convs):
    by_movie = collections.defaultdict(list)
    for mv, ids in convs:
        for a, b in zip(ids, ids[1:]):
            x, y = tokenize(lines[a][1]), tokenize(lines[b][1])
            if 1 <= len(x) <= MAXLEN and 1 <= len(y) <= MAXLEN: by_movie[mv].append((x, y))
    mv = sorted(by_movie); random.Random(0).shuffle(mv); nv = max(1, len(mv) // 20)
    val = [p for m in mv[:nv] for p in by_movie[m]]; tr = [p for m in mv[nv:] for p in by_movie[m]]
    return tr, val

# ---------------- n-gram baseline ----------------
def kn3(train_seqs, val_seqs, V, d=0.75):
    """interpolated Kneser-Ney trigram over reply sequences (<s> <s> w1 .. wn </s>); returns perplexity on val."""
    c3, c2c, cont2, cont1 = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    n1p_h2, n1p_h1 = collections.Counter(), collections.Counter()
    for s in train_seqs:
        w = ["<s>", "<s>"] + s + ["</s>"]
        for i in range(2, len(w)): c3[(w[i-2], w[i-1], w[i])] += 1
    for (a, b, c), n in c3.items():
        c2c[(a, b)] += n; n1p_h2[(a, b)] += 1; cont2[(b, c)] += 1
    for (b, c), n in cont2.items(): cont1[c] += 1; n1p_h1[b] += 1
    cont2_h = collections.Counter()
    for (b, c), n in cont2.items(): cont2_h[b] += n
    tot1 = sum(cont1.values())
    def p1(c): return (max(cont1[c] - d, 0) / tot1) + (d * len(cont1) / tot1) / V
    def p2(b, c):
        h = cont2_h[b]
        if not h: return p1(c)
        return max(cont2[(b, c)] - d, 0) / h + d * n1p_h1[b] / h * p1(c)
    def p3(a, b, c):
        h = c2c[(a, b)]
        if not h: return p2(b, c)
        return max(c3[(a, b, c)] - d, 0) / h + d * n1p_h2[(a, b)] / h * p2(b, c)
    nll = n = 0
    for s in val_seqs:
        w = ["<s>", "<s>"] + s + ["</s>"]
        for i in range(2, len(w)): nll -= math.log(p3(w[i-2], w[i-1], w[i])); n += 1
    return math.exp(nll / n)

# ---------------- paper probes ----------------
PAPER_Q = ["hello !", "how are you ?", "what's your name ?", "when were you born ?", "what year were you born ?", "where are you from ?",
           "are you a man or a woman ?", "why are we here ?", "my name is david . what is my name ?", "my name is john . what is my name ?",
           "are you a leader or a follower ?", "is sky blue or black ?", "how many legs does a cat have ?", "how many legs does a spider have ?",
           "how much is ten minus two ?", "what is the color of the sky ?", "what is the purpose of life ?", "what is the purpose of living ?",
           "what is the meaning of life ?", "what is moral ?", "be moral !", "what do you think about tesla ?", "what is your job ?",
           "what do you do ?", "do you like me ?", "do you love me ?", "what is love ?", "are you smart ?"]
PERSONA = {"job": ["what is your job ?", "what do you do ?", "what do you do for a living ?", "what is your profession ?"],
           "age": ["how old are you ?", "what is your age ?", "when were you born ?", "how old are you now ?"],
           "name": ["what is your name ?", "what's your name ?", "who are you ?", "tell me your name ."],
           "home": ["where are you from ?", "where do you live ?", "where were you born ?", "where is your home ?"],
           "married": ["are you married ?", "do you have a wife ?", "do you have a husband ?", "are you single ?"],
           "kids": ["do you have kids ?", "do you have children ?", "how many children do you have ?", "are you a parent ?"],
           "likes": ["what do you like ?", "what is your favorite thing ?", "what do you love ?", "what makes you happy ?"],
           "gender": ["are you a man or a woman ?", "are you a man ?", "are you a woman ?", "are you a boy or a girl ?"]}

def main(quick=False):
    TM = 0.15 if quick else TRAIN_MIN; NS = 30 if quick else 1000; NX = 20 if quick else 500
    subprocess.call("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(0); random.seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
    lines, convs = load_cornell(); tr, val = pairs_from(lines, convs)
    if quick: tr, val = tr[:20000], val[:3000]
    log(f"pairs train {len(tr)} val {len(val)}")
    cnt = collections.Counter(w for x, y in tr for w in x + y)
    itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + [w for w, _ in cnt.most_common(VOCAB - 4)]; stoi = {w: i for i, w in enumerate(itos)}
    enc = lambda s: [stoi.get(w, 1) for w in s]
    cov = sum(cnt[w] for w in itos[4:]) / sum(cnt.values())
    R = {"data": dict(train_pairs=len(tr), val_pairs=len(val), vocab=len(itos), coverage=round(cov, 4), train_tokens=sum(len(y) + 1 for _, y in tr),
                      val_tokens=sum(len(y) + 1 for _, y in val), movies_val_share=0.05)}
    # n-gram on the same tokens (<unk> mapped)
    unk = lambda s: [w if w in stoi else "<unk>" for w in s]
    R["kn3_ppl"] = round(kn3([unk(y) for _, y in tr], [unk(y) for _, y in val], len(itos)), 2); log("KN3", R["kn3_ppl"])

    E, H, L = 512, 1024, 2
    class S2S(nn.Module):
        def __init__(s, ctx=True):
            super().__init__(); s.ctx = ctx; s.emb = nn.Embedding(len(itos), E, padding_idx=0)
            s.enc = nn.LSTM(E, H, L, batch_first=True, dropout=.3) if ctx else None
            s.dec = nn.LSTM(E, H, L, batch_first=True, dropout=.3); s.drop = nn.Dropout(.3); s.out = nn.Linear(H, len(itos))
        def encode(s, x, xl):
            if not s.ctx: return None
            pk = nn.utils.rnn.pack_padded_sequence(s.drop(s.emb(x)), xl.cpu(), batch_first=True, enforce_sorted=False)
            _, st = s.enc(pk); return st
        def forward(s, x, xl, yin):
            st = s.encode(x, xl); o, _ = s.dec(s.drop(s.emb(yin)), st); return s.out(s.drop(o))
    def batches(P, bs, shuffle):
        idx = list(range(len(P)))
        if shuffle: random.shuffle(idx)
        for i in range(0, len(idx), bs):
            b = [P[j] for j in idx[i:i + bs]]
            xs = [enc(x) for x, _ in b]; ys = [enc(y) + [3] for _, y in b]
            X = torch.zeros(len(b), MAXLEN, dtype=torch.long); XL = torch.tensor([len(x) for x in xs])
            Y = torch.zeros(len(b), MAXLEN + 1, dtype=torch.long); YI = torch.zeros(len(b), MAXLEN + 1, dtype=torch.long)
            for k, (x, y) in enumerate(zip(xs, ys)):
                X[k, :len(x)] = torch.tensor(x); Y[k, :len(y)] = torch.tensor(y); YI[k, 0] = 2; YI[k, 1:len(y)] = torch.tensor(y[:-1])
            yield X.to(dev), XL, YI.to(dev), Y.to(dev)
    def evaluate(m):
        m.eval(); nll = n = 0
        with torch.no_grad():
            for X, XL, YI, Y in batches(val, 512, False):
                lo = m(X, XL, YI); mask = Y > 0
                nll += F.cross_entropy(lo[mask], Y[mask], reduction="sum").item(); n += mask.sum().item()
        m.train(); return math.exp(nll / n)
    def train(m, minutes, tag):
        import copy
        opt = torch.optim.Adam(m.parameters(), 1e-3); curve = []; t0 = time.time(); step = 0; ep = 0; best = (1e9, None, 0); bad = 0; stop = False
        while time.time() - t0 < minutes * 60 and not stop:
            ep += 1
            for X, XL, YI, Y in batches(tr, 128, True):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda" and torch.cuda.is_bf16_supported()):
                    lo = m(X, XL, YI); mask = Y > 0; loss = F.cross_entropy(lo[mask].float(), Y[mask])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); step += 1
                if step % (50 if quick else 500) == 0:
                    p = evaluate(m); curve.append([step, round(time.time() - t0), round(p, 2)]); print("CURVE " + json.dumps({"m": tag, "step": step, "ppl": round(p, 2)}), flush=True)
                    if p < best[0]: best = (p, copy.deepcopy(m.state_dict()), step); bad = 0
                    else:
                        bad += 1
                        if bad >= 3: stop = True; break      # early stopping: 3 evaluations in a row without a new best
                if time.time() - t0 > minutes * 60: break
        if best[1] is not None: m.load_state_dict(best[1])  # keep the best checkpoint on validation
        return curve, best[2] or step, ep
    mB = S2S(ctx=False).to(dev); cB, sB, eB = train(mB, TM, "lm")
    best_B = min(p for _, _, p in cB) if cB else evaluate(mB)
    torch.manual_seed(0); mC = S2S(ctx=True).to(dev); cC, sC, eC = train(mC, TM, "s2s")
    R.update(lm_curve=cB, s2s_curve=cC, lm_ppl=round(evaluate(mB), 2), s2s_ppl=round(evaluate(mC), 2), lm_steps=sB, s2s_steps=sC, s2s_epochs=eC,
             model=dict(emb=E, hidden=H, layers=L, params=sum(p.numel() for p in mC.parameters()), optimizer="Adam 1e-3, clip 5, batch 128, dropout 0.3, early stop on val ppl (best of evals every 500 steps)"))
    log("ppl lm", R["lm_ppl"], "s2s", R["s2s_ppl"])
    mC.eval()
    def greedy(q, maxn=MAXLEN + 1):
        x = enc(tokenize(q))[:MAXLEN] or [1]
        with torch.no_grad():
            st = mC.encode(torch.tensor([x], device=dev), torch.tensor([len(x)])); tok = 2; out = []
            for _ in range(maxn):
                o, st = mC.dec(mC.emb(torch.tensor([[tok]], device=dev)), st); tok = mC.out(o[0, -1]).argmax().item()
                if tok == 3: break
                out.append(itos[tok])
        return " ".join(out)
    def beam(q, k=5, maxn=MAXLEN + 1):
        x = enc(tokenize(q))[:MAXLEN] or [1]
        with torch.no_grad():
            st0 = mC.encode(torch.tensor([x], device=dev), torch.tensor([len(x)])); B = [(0.0, [2], st0, False)]
            for _ in range(maxn):
                cand = []
                for sc, seq, st, fin in B:
                    if fin: cand.append((sc, seq, st, True)); continue
                    o, st2 = mC.dec(mC.emb(torch.tensor([[seq[-1]]], device=dev)), st); lp = F.log_softmax(mC.out(o[0, -1]).float(), -1)
                    v, i = lp.topk(k)
                    for a, b in zip(v.tolist(), i.tolist()):
                        s3 = seq + [b]
                        if len(s3) >= 4 and tuple(s3[-3:]) in {tuple(s3[j:j + 3]) for j in range(len(s3) - 3)}: continue  # no repeated trigram
                        cand.append((sc + a, s3, st2, b == 3))
                B = sorted(cand, key=lambda c: -c[0] / (len(c[1]) - 1) ** 0.7)[:k] or B
                if all(f for *_, f in B): break
        return " ".join(itos[t] for t in B[0][1][1:] if t != 3)
    R["paper_q"] = [dict(q=q, greedy=greedy(q), beam=beam(q)) for q in PAPER_Q]
    for p in R["paper_q"]: print("PROBE " + json.dumps(p), flush=True)
    R["persona"] = {k: [dict(q=q, a=greedy(q)) for q in qs] for k, qs in PERSONA.items()}
    print("PERSONA " + json.dumps(R["persona"]), flush=True)
    rng = random.Random(1); sample = rng.sample(val, NS)
    gen = [greedy(" ".join(x)) for x, _ in sample]; real = [" ".join(y) for _, y in sample]
    def top(rs, n=10): c = collections.Counter(rs); return c.most_common(n)
    R["generic"] = dict(model_top=top(gen), real_top=top(real), model_distinct=len(set(gen)), real_distinct=len(set(real)),
                        model_top10_share=sum(n for _, n in top(gen)) / NS, real_top10_share=sum(n for _, n in top(real)) / NS,
                        model_idk=sum("don't know" in g for g in gen), real_idk=sum("don't know" in r for r in real),
                        model_len=sum(len(g.split()) for g in gen) / NS, real_len=sum(len(r.split()) for r in real) / NS)
    log("generic", {k: v for k, v in R["generic"].items() if "top" not in k or "share" in k})
    # thought vectors: top-layer final encoder state for 1,500 validation contexts, PCA to 3-D
    xs = sample + rng.sample(val, NX); vecs = []
    with torch.no_grad():
        for i in range(0, len(xs), 250):
            b = xs[i:i + 250]; X = torch.zeros(len(b), MAXLEN, dtype=torch.long)
            for k, (x, _) in enumerate(b): e = enc(x); X[k, :len(e)] = torch.tensor(e)
            h, _ = mC.encode(X.to(dev), torch.tensor([len(x) for x, _ in b])); vecs.append(h[-1].float().cpu())
    V = torch.cat(vecs); V = V - V.mean(0); U, S, Vt = torch.linalg.svd(V, full_matrices=False); P3 = (V @ Vt[:3].T).numpy()
    P3 = P3 / np.abs(P3).max()
    gen2 = gen + [greedy(" ".join(x)) for x, _ in xs[NS:]]
    R["thought"] = dict(var3=[round(float(s), 4) for s in (S[:3] ** 2 / (S ** 2).sum())],
                        pts=[dict(p=[round(float(v), 4) for v in P3[i]], x=" ".join(xs[i][0]), r=" ".join(xs[i][1]), g=gen2[i]) for i in range(len(xs))])
    R["wall_s"] = round(time.time() - T0)
    if quick: log("SMOKE OK", json.dumps(R)[:300]); return
    print("SUMMARY " + json.dumps({k: R[k] for k in ("data", "kn3_ppl", "lm_ppl", "s2s_ppl", "s2s_steps", "s2s_epochs", "model")} | {"generic": {k: v for k, v in R["generic"].items() if not k.endswith("_top")}}), flush=True)
    os.makedirs("/content/out", exist_ok=True); json.dump(R, open("/content/out/result.json", "w"))
    from huggingface_hub import HfApi
    HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(path_or_fileobj="/content/out/result.json", path_in_repo="ncm-exp/result.json",
                                                            repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
    print("NCM_DONE", flush=True)

def selftest():
    s = tokenize("I don't know, Bob! It's 9 o'clock... <u>Really</u>?")
    assert s == ["i", "don't", "know", ",", "bob", "!", "it's", "9", "o'clock", ".", ".", ".", "really", "?"], s
    tr = [["a", "b", "c"], ["a", "b", "d"], ["b", "c"]] * 20; va = [["a", "b", "c"], ["c", "a"]]
    p = kn3(tr, va, 10); assert 1 < p < 10, p
    # probabilities sum to ~1 over the vocab for one history
    print("selftest OK: tokenizer, KN3 ppl", round(p, 2), "| paper questions", len(PAPER_Q), "| persona sets", len(PERSONA))

if __name__ == "__main__":
    if SELF: selftest()
    else: main(quick=True); main()
