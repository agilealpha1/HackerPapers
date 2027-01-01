"""BERT episode, our own tests on one cloud GPU. Each part prints  RES <part> <chunk> <chunks> <gz+b64 json>  so nothing has to be downloaded.
fill : guess a hidden word in AG News from both sides / left only / right only / k words of right context; GPT-2 small as a model trained left to right
nsp  : next sentence head on CNN articles: true next, order swapped, same article but far away, other article
sense: 20 words with several meanings (CoarseWSD-20): which layer tells the meanings apart; 3D places for the film
few  : SST-2 with few labels: pre-trained BERT, the same network from zero, word counts + logistic regression"""
import base64, gzip, json, os, random, re, subprocess, sys, time, urllib.request
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers", "datasets", "scikit-learn"], check=False)
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, BertConfig, BertForMaskedLM, BertForNextSentencePrediction, BertForSequenceClassification, BertModel, GPT2LMHeadModel
dev = "cuda"; assert torch.cuda.is_available(); print("GPU", torch.cuda.get_device_name(0), flush=True)
NAME = "google-bert/bert-base-uncased"; tok = AutoTokenizer.from_pretrained(NAME)
def out(part, d):
    b = base64.b64encode(gzip.compress(json.dumps(d).encode())).decode(); c = [b[i:i + 3000] for i in range(0, len(b), 3000)]
    for i, x in enumerate(c): print("RES", part, i, len(c), x, flush=True)
half = dict(torch_dtype=torch.float16)

@torch.no_grad()
def fill():
    rng = random.Random(1); gt = AutoTokenizer.from_pretrained("openai-community/gpt2"); vb = tok.get_vocab()
    cand = [w for w in vb if w.isalpha() and w.isascii() and len(w) >= 3 and len(gt.encode(" " + w)) == 1]; ci = {w: i for i, w in enumerate(cand)}
    bid = torch.tensor([vb[w] for w in cand], device=dev); gid = torch.tensor([gt.encode(" " + w)[0] for w in cand], device=dev); print("shared words", len(cand))
    stop = set("the and for that with from this has have was were are its his her their they will would but not said new who which been had after about more than into over out one two first last also could may can she him them our your you all any some when what where while there here other its be is on in at to of by as it he an a or".split())
    I = []
    for r in load_dataset("fancyzhx/ag_news", split="test"):
        t = r["text"]
        if re.search(r"[#&\\<>]|http", t): continue
        w = t.split(); ok = [i for i in range(10, len(w) - 10) if w[i] in ci]
        if ok: I.append((w, rng.choice(ok)))
    rng.shuffle(I); I = I[:4000]; print("items", len(I)); y = torch.tensor([ci[w[i]] for w, i in I]); content = np.array([w[i] not in stop for w, i in I])
    bm = BertForMaskedLM.from_pretrained(NAME, **half).to(dev).eval(); gm = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", **half).to(dev).eval()
    def bert(texts):
        P = []
        for k in range(0, len(texts), 64):
            e = tok(texts[k:k + 64], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev); lo = bm(**e).logits.float(); m = e.input_ids == tok.mask_token_id; assert (m.sum(1) == 1).all(); P.append(lo[m][:, bid].softmax(-1).cpu())
        return torch.cat(P)
    def gpt(texts):
        P = []
        for s in texts: P.append(gm(torch.tensor([gt.encode(s)], device=dev)).logits[0, -1].float()[gid].softmax(-1).cpu())
        return torch.stack(P)
    J = lambda a: " ".join(a); M = tok.mask_token
    pr = {"both": bert([J(w[:i] + [M] + w[i + 1:]) for w, i in I]), "left": bert([J(w[:i] + [M]) for w, i in I]), "right": bert([J([M] + w[i + 1:]) for w, i in I]), "gpt2_left": gpt([J(w[:i]) for w, i in I])}
    for k in (1, 2, 3, 5, 8): pr[f"r{k}"] = bert([J(w[:i] + [M] + w[i + 1:i + 1 + k]) for w, i in I])
    R = {}
    for k, p in pr.items():
        hit = (p.argmax(1) == y).numpy(); t5 = (p.topk(5).indices == y[:, None]).any(1).numpy(); R[k] = dict(top1=float(hit.mean()), top5=float(t5.mean()), content1=float(hit[content].mean()), content5=float(t5[content].mean()), p=float(p[torch.arange(len(y)), y].mean())); print(k, R[k], flush=True)
    hb, hl, hg = [(pr[k].argmax(1) == y).numpy() for k in ("both", "left", "gpt2_left")]; bo = np.random.default_rng(0); ix = [bo.integers(0, len(y), len(y)) for _ in range(1000)]; ci95 = {n: np.percentile([100 * (hb[j].mean() - h[j].mean()) for j in ix], [2.5, 97.5]).tolist() for n, h in (("both-left", hl), ("both-gpt2", hg))}
    ex = []
    for j in np.where(hb & ~hl & ~hg & content)[0]:
        w, i = I[j]
        if len(w) < 34: ex.append(dict(before=J(w[:i]), word=w[i], after=J(w[i + 1:]), **{k: [[cand[int(a)], round(float(b), 3)] for b, a in zip(*pr[k][j].topk(5))] for k in ("both", "left", "right", "gpt2_left")}))
    out("fill", dict(n=len(y), n_content=int(content.sum()), cands=len(cand), res=R, ci=ci95, ex=ex[:150]))

@torch.no_grad()
def nsp():
    rng = random.Random(2); m = BertForNextSentencePrediction.from_pretrained(NAME, **half).to(dev).eval(); A = []
    for r in load_dataset("abisee/cnn_dailymail", "3.0.0", split="test").select(range(4000)):
        t = re.sub(r"^.{0,60}?\(CNN\)\s*(--)?\s*", "", r["article"]); s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t)]; s = [x for x in s]
        if len(s) >= 14: A.append(s)
    good = lambda x: 6 <= len(x.split()) <= 40 and x[0].isupper() and x[-1] in ".!?"; P = {k: [] for k in ("next", "swap", "far", "other")}
    for a, s in enumerate(A):
        c = [i for i in range(len(s) - 8) if good(s[i]) and good(s[i + 1])]
        if not c: continue
        i = rng.choice(c); far = [j for j in range(len(s)) if abs(j - i) >= 6 and good(s[j])]; o = A[(a + 1 + rng.randrange(len(A) - 1)) % len(A)]; oo = [x for x in o if good(x)]
        if not far or not oo: continue
        P["next"].append((s[i], s[i + 1])); P["swap"].append((s[i + 1], s[i])); P["far"].append((s[i], s[rng.choice(far)])); P["other"].append((s[i], rng.choice(oo)))
    R = {}
    for k, L in P.items():
        L = L[:2000]; q = []
        for b in range(0, len(L), 64):
            e = tok([x for x, _ in L[b:b + 64]], [x for _, x in L[b:b + 64]], return_tensors="pt", padding=True, truncation=True, max_length=192).to(dev); q += m(**e).logits.float().softmax(-1)[:, 0].tolist()
        R[k] = dict(n=len(L), yes=float(np.mean(np.array(q) > .5)), p=[round(x, 3) for x in q[:200]], ex=[[a, b, round(x, 3)] for (a, b), x in list(zip(L, q))[:40]]); print("nsp", k, R[k]["n"], R[k]["yes"], flush=True)
    out("nsp", R)

@torch.no_grad()
def sense():
    m = BertModel.from_pretrained(NAME, **half).to(dev).eval(); U = "https://raw.githubusercontent.com/danlou/bert-disambiguation/master/data/CoarseWSD-20/"; get = lambda p: urllib.request.urlopen(U + p, timeout=60).read().decode("utf-8")
    W = "apple arm bank bass bow chair club crane deck digit hood java mole pitcher pound seal spring square trunk yard".split(); R = {}; V = {}
    def emb(rows):
        E = []
        for k in range(0, len(rows), 32):
            b = rows[k:k + 32]; e = tok([w for _, w in b], is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=200); h = torch.stack(m(**e.to(dev), output_hidden_states=True).hidden_states).float()
            for j, (i, _) in enumerate(b):
                q = [a for a, w in enumerate(e.word_ids(j)) if w == i]; E.append(h[:, j, q].mean(1).cpu() if q else torch.full((13, 768), float("nan")))
        return torch.stack(E)
    for w in W:
        cl = json.loads(get(w + "/classes_map.txt")); D = {}; rng = random.Random(3)
        for sp, cap in (("train", 600), ("test", 400)):
            L = [l.split("\t") for l in get(f"{w}/{sp}.data.txt").strip().split("\n")]; G = [int(x) for x in get(f"{w}/{sp}.gold.txt").split()]; z = [(int(a), b.split(), g) for (a, b), g in zip(L, G)]; rng.shuffle(z); z = z[:cap]; e = emb([(a, b) for a, b, _ in z]); ok = ~torch.isnan(e[:, 0, 0]); D[sp] = (torch.nn.functional.normalize(e[ok], dim=-1), np.array([g for _, _, g in z])[ok.numpy()], [q for q, o in zip(z, ok.tolist()) if o], e[ok])
        (a, ya, _, _), (b, yb, zb, rb) = D["train"], D["test"]; acc, bal = [], []
        for l in range(13):
            p = ya[(b[:, l] @ a[:, l].T).argmax(1).numpy()]; acc.append(float((p == yb).mean())); bal.append(float(np.mean([(p[yb == c] == c).mean() for c in set(yb)])))
        R[w] = dict(classes=cl, n=len(yb), acc=acc, bal=bal, major=float(np.bincount(yb).max() / len(yb))); print(w, len(yb), "maj %.2f" % R[w]["major"], [round(x, 2) for x in acc], flush=True); V[w] = (rb, yb, zb)
    F = {}
    for w in ("bank", "spring", "crane", "seal", "java", "bass"):
        rb, yb, zb = V[w]; keep = []
        for c in sorted(set(yb)): keep += list(np.where(yb == c)[0][:70])
        X = rb[keep].numpy(); prev = None; pos = []
        for l in range(12, -1, -1):
            x = X[:, l] - X[:, l].mean(0); u, s, vt = np.linalg.svd(x, full_matrices=False); q = u[:, :3] * s[:3]; q /= np.sqrt((q ** 2).sum(1)).mean()
            if prev is not None: a, _, c = np.linalg.svd(q.T @ prev); q = q @ (a @ c)
            prev = q; pos.append(np.round(q, 3).tolist())
        F[w] = dict(pos=pos[::-1], y=yb[keep].tolist(), text=[" ".join(zb[i][1][max(0, zb[i][0] - 9):zb[i][0] + 10]) for i in keep])
    out("sense", dict(words=R, film=F))

def few():
    from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression
    d = load_dataset("stanfordnlp/sst2"); seen = set(d["validation"]["sentence"]); tr = [(r["sentence"], r["label"]) for r in d["train"] if r["sentence"] not in seen and len(r["sentence"].split()) >= 4]; va = d["validation"]; yv = np.array(va["label"]); ev = tok(list(va["sentence"]), return_tensors="pt", padding=True, truncation=True, max_length=80); R = []
    def run(x, y, pre, lr, seed, steps):
        torch.manual_seed(seed); np.random.seed(seed); m = (BertForSequenceClassification.from_pretrained(NAME, num_labels=2) if pre else BertForSequenceClassification(BertConfig(num_labels=2))).to(dev); op = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.01); sc = torch.amp.GradScaler("cuda"); wm = max(1, steps // 10); e = tok(x, return_tensors="pt", padding=True, truncation=True, max_length=64); yt = torch.tensor(y); m.train(); order = []
        for s in range(steps):
            if len(order) < 32: order += np.random.permutation(len(x)).tolist()
            b, order = order[:32], order[32:]
            for g in op.param_groups: g["lr"] = lr * min((s + 1) / wm, (steps - s) / max(1, steps - wm))
            n = int(e.attention_mask[b].sum(1).max())
            with torch.autocast("cuda", dtype=torch.float16): l = m(input_ids=e.input_ids[b, :n].to(dev), attention_mask=e.attention_mask[b, :n].to(dev), labels=yt[b].to(dev)).loss
            op.zero_grad(); sc.scale(l).backward(); sc.unscale_(op); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(op); sc.update()
        m.eval(); p = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for k in range(0, len(yv), 128): p += m(input_ids=ev.input_ids[k:k + 128].to(dev), attention_mask=ev.attention_mask[k:k + 128].to(dev)).logits.argmax(1).tolist()
        return float((np.array(p) == yv).mean())
    for n in (32, 100, 320, 1000, 3200, 10000):
        for seed in range(3):
            z = random.Random(100 + seed).sample(tr, n); x, y = [a for a, _ in z], [b for _, b in z]; st = max(150, 3 * n // 32); v = TfidfVectorizer(ngram_range=(1, 2)); X = v.fit_transform(x); lr = float((LogisticRegression(C=10, max_iter=2000).fit(X, y).predict(v.transform(va["sentence"])) == yv).mean())
            row = dict(n=n, seed=seed, steps=st, bert=run(x, y, 1, 3e-5, seed, st), zero_3e5=run(x, y, 0, 3e-5, seed, st), zero_1e4=run(x, y, 0, 1e-4, seed, st), counts=lr); R.append(row); print("few", row, flush=True)
    out("few", dict(rows=R, major=float(max(yv.mean(), 1 - yv.mean())), n_test=len(yv)))

t0 = time.time(); bad = []
for f in (fill, nsp, sense, few):
    try: f(); torch.cuda.empty_cache(); print(f"PART {f.__name__} done {time.time() - t0:.0f}s", flush=True)
    except Exception as e: import traceback; traceback.print_exc(); bad.append(f.__name__); print("PART", f.__name__, "FAILED", flush=True)
print("ALL_DONE failed:", bad, flush=True)
