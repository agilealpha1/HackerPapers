# Our own test (not from the paper): Shazeer et al. 2017 "Outrageously Large Neural Networks: The Sparsely-Gated
# Mixture-of-Experts Layer", the MoE layer written from equations (1)-(11), in a small version of the paper's
# language model (Appendix C.1: embedding -> LSTM -> MoE -> LSTM -> softmax, residual connections, sigmoid on the
# MoE output, dropout), character level, trained on the paper's own text.
#   check 1: equation (9) (closed-form P(x,i)) against a Monte-Carlo estimate of equation (8);
#   test  A: Appendix A Table 6 in miniature: the same 6 (w_importance, w_load) pairs, 32 experts, k = 4, 3 seeds;
#   test  B: capacity at fixed compute: 4 (all active), 32 and 256 experts, k = 4: parameters, step time, held-out bits;
#   extra : expert-usage history over training (the "rich get richer" collapse) and which characters each expert takes.
import os, json, math, time, base64, gzip, pathlib, random
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi
dev = "cuda"
print("gpu", torch.cuda.get_device_name(0), flush=True)
TEXT = gzip.decompress(base64.b64decode(TEXT_B64)).decode("utf-8")
chars = sorted(set(TEXT)); NV = len(chars); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in TEXT], device=dev)
D, DH, K, T, B, STEPS, LR = 128, 256, 4, 128, 32, 1500, 3e-3
BLK = 2048; nb = len(TEXT) // BLK
val_blocks = [b for b in range(nb) if b % 10 == 5]
tr_starts = [s for b in range(nb) if b % 10 != 5 for s in range(b * BLK, (b + 1) * BLK - T - 1, 4)]
val_starts = [s for b in val_blocks for s in range(b * BLK, (b + 1) * BLK - T - 1, T)]
VX = torch.stack([data[s:s + T] for s in val_starts]); VY = torch.stack([data[s + 1:s + T + 1] for s in val_starts])
print("chars", len(TEXT), "vocab", NV, "train windows", len(tr_starts), "val windows", len(val_starts), flush=True)
Phi = lambda z: 0.5 * (1 + torch.erf(z / math.sqrt(2)))
def cv2(v): return v.float().var() / (v.float().mean() ** 2 + 1e-10)          # squared coefficient of variation

class MoE(nn.Module):
    def __init__(s, n, k):
        super().__init__(); s.n, s.k = n, k
        s.Wg = nn.Parameter(torch.zeros(D, n)); s.Wn = nn.Parameter(torch.zeros(D, n))   # Appendix A: init to all zeros
        s.W1 = nn.Parameter(torch.randn(n, D, DH) / math.sqrt(D)); s.b1 = nn.Parameter(torch.zeros(n, DH))
        s.W2 = nn.Parameter(torch.randn(n, DH, D) / math.sqrt(DH)); s.b2 = nn.Parameter(torch.zeros(n, D))
    def forward(s, x):                                                       # x: (N, D)
        clean = x @ s.Wg                                                     # (x . Wg)
        std = F.softplus(x @ s.Wn)                                           # Softplus((x . Wnoise))
        H = clean + torch.randn_like(clean) * std if s.training else clean   # eq. (4)
        kk = min(s.k + 1, s.n); top, idx = H.topk(kk, dim=1)
        keep = torch.full_like(H, float("-inf")).scatter(1, idx[:, :s.k], top[:, :s.k])   # eq. (5) KeepTopK
        G = torch.softmax(keep, dim=1)                                       # eq. (3)
        if s.training and s.k < s.n:                                         # eq. (9): threshold = kth_excluding(H, k, i)
            thr_in, thr_out = top[:, s.k:s.k + 1], top[:, s.k - 1:s.k]       # i in top k -> (k+1)-th; else k-th
            thr = torch.where(H >= thr_out, thr_in, thr_out)
            P = Phi((clean - thr) / std)
        else:
            P = (G > 0).float()
        y = torch.zeros_like(x)
        for e in range(s.n):                                                 # eq. (1): only experts with G > 0 run
            r = (G[:, e] > 0).nonzero(as_tuple=True)[0]
            if r.numel() == 0: continue
            h = F.relu(x[r] @ s.W1[e] + s.b1[e]) @ s.W2[e] + s.b2[e]
            y.index_add_(0, r, G[r, e:e + 1] * h)
        imp = G.sum(0); load = P.sum(0); count = (G > 0).float().sum(0)      # eq. (6), eq. (10), real counts
        return y, imp, load, count, G

class LM(nn.Module):                                                         # Appendix C.1 in miniature
    def __init__(s, n, k):
        super().__init__(); s.emb = nn.Embedding(NV, D); s.l1 = nn.LSTM(D, D, batch_first=True)
        s.moe = MoE(n, k); s.l2 = nn.LSTM(D, D, batch_first=True); s.out = nn.Linear(D, NV); s.dp = nn.Dropout(0.1)
    def forward(s, x):
        h = s.dp(s.emb(x)); h = h + s.dp(s.l1(h)[0]); b, t, d = h.shape
        y, imp, load, count, G = s.moe(h.reshape(-1, d))
        h = h + s.dp(torch.sigmoid(y).reshape(b, t, d)); h = h + s.dp(s.l2(h)[0])
        return s.out(h), imp, load, count, G

def batch(g):
    ii = torch.randint(len(tr_starts), (B,), generator=g)
    st = torch.tensor([tr_starts[i] for i in ii], device=dev)
    o = st[:, None] + torch.arange(T + 1, device=dev)[None]
    w = data[o]; return w[:, :-1], w[:, 1:]
@torch.no_grad()
def val_bits(m):
    m.eval(); tot = 0.0
    for i in range(0, len(VX), 64):
        lo = m(VX[i:i + 64])[0]; tot += F.cross_entropy(lo.reshape(-1, NV), VY[i:i + 64].reshape(-1), reduction="sum").item()
    m.train(); return tot / VY.numel() / math.log(2)

def run(n, k, wi, wl, seed, hist=False, steps=STEPS):
    torch.manual_seed(seed); random.seed(seed); g = torch.Generator().manual_seed(seed)
    m = LM(n, k).to(dev); opt = torch.optim.Adam(m.parameters(), lr=LR)
    curve, H_, t0 = [], [], time.time(); torch.cuda.synchronize()
    for st in range(1, steps + 1):
        x, y = batch(g); lo, imp, load, count, _ = m(x)
        ce = F.cross_entropy(lo.reshape(-1, NV), y.reshape(-1))
        loss = ce + wi * cv2(imp) + wl * cv2(load)                           # eq. (7) + eq. (11)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if hist and (st % 25 == 0 or st == 1): H_.append([st, (count / count.sum()).cpu().numpy().round(4).tolist()])
        if st % 100 == 0: curve.append([st, round(val_bits(m), 4), round(ce.item() / math.log(2), 4)])
    torch.cuda.synchronize(); secs = time.time() - t0
    # Table 6 metrics, averaged over several training batches (noise on, as in training)
    gm = torch.Generator().manual_seed(999); ci, cl, mx, cvc = [], [], [], []
    with torch.no_grad():
        for _ in range(10):
            x, _y = batch(gm); _, imp, load, count, _G = m(x)
            ci.append(cv2(imp).sqrt().item()); cl.append(cv2(load).sqrt().item()); mx.append((count.max() / count.mean()).item()); cvc.append(cv2(count).sqrt().item())
    best = min(c[1] for c in curve)
    r = dict(n=n, k=k, wi=wi, wl=wl, seed=seed, cv_imp=sum(ci) / 10, cv_load=sum(cl) / 10, max_over_mean=sum(mx) / 10, cv_count=sum(cvc) / 10,
             best_val=best, final_val=curve[-1][1], curve=curve, secs=secs, ms_step=secs / steps * 1000,
             params_moe=sum(p.numel() for p in m.moe.parameters()), params_all=sum(p.numel() for p in m.parameters()))
    print("RUN", n, k, wi, wl, seed, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items() if a not in ("curve",)}, flush=True)
    return r, H_, m

# ---------- check 1: equation (9) vs Monte Carlo of equation (8) ----------
torch.manual_seed(1); n_, k_ = 8, 2; clean = torch.randn(n_, dtype=torch.float64) * 1.5; std = F.softplus(torch.randn(n_, dtype=torch.float64))
H0 = clean + torch.randn(n_, dtype=torch.float64) * std; worst = 0.0; rows = []
for i in range(n_):
    others = torch.cat([H0[:i], H0[i + 1:]]); kth = others.topk(k_).values[-1]
    closed = Phi((clean[i] - kth) / std[i]).item()
    mc = ((clean[i] + torch.randn(2_000_000, dtype=torch.float64) * std[i]) > kth).double().mean().item()
    worst = max(worst, abs(closed - mc)); rows.append([round(closed, 4), round(mc, 4)])
print("EQ9 check, max |closed - MC| =", worst, rows, flush=True)

res = dict(n_chars=len(TEXT), vocab=NV, hp=dict(D=D, DH=DH, K=K, T=T, B=B, steps=STEPS, lr=LR), eq9_rows=rows, eq9_maxdiff=worst,
           split="blocks of %d chars, every 10th held out (%d of %d blocks)" % (BLK, len(val_blocks), nb), gpu=torch.cuda.get_device_name(0))
# ---------- test A: Table 6 in miniature ----------
TABLE6 = [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2), (0.1, 0.1), (0.01, 0.01), (1.0, 1.0)]
A, hists = [], {}
for (wi, wl) in TABLE6:
    for seed in (0, 1, 2):
        r, h, m = run(32, K, wi, wl, seed, hist=(seed == 0)); A.append(r)
        if seed == 0:
            hists[f"{wi}_{wl}"] = h
            if (wi, wl) in ((0.0, 0.0), (0.1, 0.1)):      # which characters each expert takes (top-1 gate, held-out text)
                m.eval()
                with torch.no_grad():
                    hh = m.dp(m.emb(VX)); hh = hh + m.l1(hh)[0]; _, _, _, _, G = m.moe(hh.reshape(-1, D))
                top1 = G.argmax(1).cpu(); cur = VX.reshape(-1).cpu(); M = torch.zeros(NV, 32)
                M.index_put_((cur, top1), torch.ones(len(cur)), accumulate=True)
                res[f"route_{wi}_{wl}"] = M.int().tolist()
    res["A"] = A; res["hist"] = hists
    pathlib.Path("out").mkdir(exist_ok=True); pathlib.Path("out/result.json").write_text(json.dumps(res))
# ---------- test B: more experts, same compute per character ----------
Bres = []
for n in (4, 32, 256):
    for seed in (0, 1, 2):
        r, _, _ = run(n, K, 0.1, 0.1, seed); Bres.append(r)
res["B"] = Bres; res["route_chars"] = chars
pathlib.Path("out/result.json").write_text(json.dumps(res))
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="out/result.json", path_in_repo="sparsemoe/exp1/result.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
print("UPLOADED", flush=True)
