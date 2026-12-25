# Our own test (not from the paper): implement Phuong & Hutter 2022 "Formal Algorithms for Transformers" line by line
# (Algorithms 1-7, 10 DTransformer, 13 DTraining, 14 DInference) in PyTorch, with the paper's conventions:
# matrices act on column vectors, X is d_e x l, Score S = K^T Q is l_z x l_x, softmax normalises over t_z (eq. 2),
# Mask[t_z, t_x] = [[t_z <= t_x]] (eq. 3). Batching is done with torch.func.vmap so each function sees ONE sequence,
# exactly like the pseudocode.
# Checks: (1) Algorithm 4 vs torch scaled_dot_product_attention, (2) causality of Algorithm 10, (3) parameter count vs
# a formula read off Algorithm 10's parameter list. Then train on the paper's own text (character level):
#   run "alg13": Algorithm 13 as written: one sequence per update, plain SGD on the summed log loss;
#   run "adam":  the same model with Adam on mini-batches of 32 (the paper: "Adam is used most often these days").
# Both see the same number of training sequences. Samples come from Algorithm 14 at several temperatures.
import os, json, math, time, base64, gzip, inspect, pathlib, random
import torch, torch.nn.functional as F
from torch.func import vmap, functional_call
from huggingface_hub import HfApi
dev = "cuda"; torch.manual_seed(0); random.seed(0)
print("gpu", torch.cuda.get_device_name(0), flush=True)
TEXT = gzip.decompress(base64.b64decode(TEXT_B64)).decode("utf-8")
chars = sorted(set(TEXT)); NV = len(chars) + 3                       # + mask_token, bos_token, eos_token (Sec. 4)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
LMAX, L, H, DE, DMLP = 128, 4, 4, 128, 512; DATTN = DMID = DE // H

# ---------------- the pseudocode, one function per algorithm ----------------
def token_embedding(v, We): return We[:, v]                                    # Algorithm 1 (v may be a vector of IDs)
def positional_embedding(l, Wp): return Wp[:, l]                               # Algorithm 2
def attention(X, Z, Wq, bq, Wk, bk, Wv, bv, mask):                             # Algorithm 4
    Q = Wq @ X + bq[:, None]                                                   # line 1
    K = Wk @ Z + bk[:, None]                                                   # line 2
    V = Wv @ Z + bv[:, None]                                                   # line 3
    S = K.T @ Q                                                                # line 4, l_z x l_x
    S = S.masked_fill(~mask, float("-inf"))                                    # line 5
    return V @ torch.softmax(S / math.sqrt(Q.shape[0]), dim=0)                 # line 6, softmax over t_z (eq. 2)
def mh_attention(X, Z, W, mask):                                               # Algorithm 5
    Y = torch.cat([attention(X, Z, *W["h"][h], mask) for h in range(len(W["h"]))], 0)   # lines 1-3
    return W["Wo"] @ Y + W["bo"][:, None]                                      # line 4
def layer_norm(e, g, b):                                                       # Algorithm 6 (columns)
    m = e.mean(0, keepdim=True); v = ((e - m) ** 2).mean(0, keepdim=True)
    return (e - m) / torch.sqrt(v + 1e-5) * g[:, None] + b[:, None]            # (+1e-5 for numerical safety)
def unembedding(e, Wu): return torch.softmax(Wu @ e, dim=0)                    # Algorithm 7
def d_transformer(x, th, return_attn=False):                                   # Algorithm 10
    l = x.shape[0]; t = torch.arange(l, device=x.device)
    X = token_embedding(x, th["We"]) + positional_embedding(t, th["Wp"])       # lines 1-3
    mask = t[:, None] <= t[None, :]                                            # Mask[t, t'] = [[t <= t']]
    for b in th["blocks"]:                                                     # line 4
        Xt = layer_norm(X, b["g1"], b["b1"])                                   # line 5
        X = X + mh_attention(Xt, Xt, b["W"], mask)                             # line 6
        Xt = layer_norm(X, b["g2"], b["b2"])                                   # line 7
        X = X + b["Wm2"] @ F.gelu(b["Wm1"] @ Xt + b["bm1"][:, None]) + b["bm2"][:, None]   # line 8
    X = layer_norm(X, th["g"], th["b"])                                        # line 10
    return unembedding(X, th["Wu"])                                            # line 11: P, N_V x l
CORE = [token_embedding, positional_embedding, attention, mh_attention, layer_norm, unembedding, d_transformer]
core_lines = sum(len([s for s in inspect.getsource(f).splitlines() if s.strip()]) for f in CORE)

def init():
    r = lambda *s: (torch.randn(*s, device=dev) * 0.02).requires_grad_()
    z = lambda *s: torch.zeros(*s, device=dev, requires_grad=True); o = lambda *s: torch.ones(*s, device=dev, requires_grad=True)
    blocks = [dict(g1=o(DE), b1=z(DE), g2=o(DE), b2=z(DE), Wm1=r(DMLP, DE), bm1=z(DMLP), Wm2=r(DE, DMLP), bm2=z(DE),
                   W=dict(h=[[r(DATTN, DE), z(DATTN), r(DATTN, DE), z(DATTN), r(DMID, DE), z(DMID)] for _ in range(H)], Wo=r(DE, H * DMID), bo=z(DE)))
              for _ in range(L)]
    return dict(We=r(DE, NV), Wp=r(DE, LMAX), blocks=blocks, g=o(DE), b=z(DE), Wu=r(NV, DE))
def leaves(th):
    out = []
    def walk(o):
        if isinstance(o, dict): [walk(v) for v in o.values()]
        elif isinstance(o, list): [walk(v) for v in o]
        else: out.append(o)
    walk(th); return out
th = init(); n_params = sum(p.numel() for p in leaves(th))
# formula from Algorithm 10's parameter list and eq. (4): W_e, W_p, per layer (H heads of q,k,v + W_o,b_o + 2 layer norms + MLP), final LN, W_u
per_layer = H * (2 * (DATTN * DE + DATTN) + (DMID * DE + DMID)) + (DE * H * DMID + DE) + 4 * DE + (DMLP * DE + DMLP + DE * DMLP + DE)
formula = DE * NV + DE * LMAX + L * per_layer + 2 * DE + NV * DE
print("params", n_params, "formula", formula, "core lines", core_lines, flush=True)

# ---------------- checks ----------------
with torch.no_grad():
    X = torch.randn(DE, 40, device=dev); b = th["blocks"][0]["W"]["h"][0]; t = torch.arange(40, device=dev); m = t[:, None] <= t[None, :]
    ours = attention(X, X, *b, m)
    q = (b[0] @ X + b[1][:, None]).T[None, None]; k = (b[2] @ X + b[3][:, None]).T[None, None]; v = (b[4] @ X + b[5][:, None]).T[None, None]
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)[0, 0].T
    sdpa_diff = (ours - ref).abs().max().item()
    x = torch.randint(0, NV - 3, (64,), device=dev); P1 = d_transformer(x, th); x2 = x.clone(); x2[40:] = (x2[40:] + 7) % (NV - 3); P2 = d_transformer(x2, th)
    causal_before = (P1[:, :40] - P2[:, :40]).abs().max().item(); causal_after = (P1[:, 40:] - P2[:, 40:]).abs().max().item()
print("check sdpa max diff %.2e  causal: changed tokens 41-64 -> columns 1-40 differ by %.2e, columns 41-64 by %.2e" % (sdpa_diff, causal_before, causal_after), flush=True)

# ---------------- data: the paper's own text, character level, chunks of l_max ----------------
ids = torch.tensor([stoi[c] for c in TEXT], device=dev)
# clean split: the text is cut into blocks of 2048 characters, every 10th block is held out, and no chunk crosses a block edge
BLK = 2048; nb = len(ids) // BLK
val_blocks = [b for b in range(nb) if b % 10 == 5]; tr_blocks = [b for b in range(nb) if b % 10 != 5]
tr_starts = [b * BLK + o for b in tr_blocks for o in range(0, BLK - LMAX + 1, 16)]            # any offset inside a training block
val_starts = [b * BLK + o for b in val_blocks for o in range(0, BLK - LMAX + 1, LMAX)]        # disjoint chunks inside held-out blocks
chunk = lambda s: ids[s:s + LMAX]
VAL = torch.stack([chunk(s) for s in val_starts])
def nll_bits(th, xb):                                         # mean bits per character, Algorithm 13 line 5 averaged
    P = vmap(d_transformer, in_dims=(0, None))(xb, th)        # B x N_V x l
    lp = torch.log(P[:, :, :-1].clamp_min(1e-12)).gather(1, xb[:, None, 1:])[:, 0]
    return -lp.mean() / math.log(2)
def evaluate(th):
    with torch.no_grad(): return round(sum(nll_bits(th, VAL[i:i + 64]).item() for i in range(0, len(VAL), 64)) / math.ceil(len(VAL) / 64), 4)
TRS = torch.stack([chunk(s) for s in random.Random(3).sample(tr_starts, 512)])   # fixed training sample for train bits
def sample_starts(n, rng): return [tr_starts[rng.randrange(len(tr_starts))] for _ in range(n)]
SEQS = 64000; EVERY = 2000
def train(kind, eta):
    torch.manual_seed(0); th = init(); ps = leaves(th); rng = random.Random(2); curve = []; seen = 0; t0 = time.time()
    opt = torch.optim.Adam(ps, lr=eta) if kind == "adam" else None
    while seen < SEQS:
        if seen >= len(curve) * EVERY: curve.append([seen, evaluate(th)])
        bs = 32 if kind == "adam" else 1
        xb = torch.stack([chunk(s) for s in sample_starts(bs, rng)])
        if kind == "adam":
            loss = nll_bits(th, xb); opt.zero_grad(); loss.backward(); opt.step()
        else:                                                   # Algorithm 13 lines 4-6: summed log loss, theta <- theta - eta grad
            P = d_transformer(xb[0], th); loss = -torch.log(P[:, :-1].clamp_min(1e-12)).gather(0, xb[0][None, 1:]).sum()
            g = torch.autograd.grad(loss, ps)
            with torch.no_grad():
                for p, gi in zip(ps, g): p -= eta * gi
        seen += bs
        if not math.isfinite(loss.item()): curve.append([seen, None]); break
    curve.append([seen, evaluate(th)])
    with torch.no_grad(): trb = round(sum(nll_bits(th, TRS[i:i + 64]).item() for i in range(0, len(TRS), 64)) / math.ceil(len(TRS) / 64), 4)
    print("RESULT", kind, eta, "val bits/char", curve[-1][1], "train bits/char", trb, "secs %.0f" % (time.time() - t0), flush=True)
    return th, dict(kind=kind, eta=eta, curve=curve, secs=time.time() - t0, train_bits=trb, steps=seen // (32 if kind == "adam" else 1))
def d_inference(x, th, l_gen, tau, gen):                     # Algorithm 14
    l = x.shape[0]
    for i in range(l_gen):
        P = d_transformer(x[-LMAX:], th); p = P[:, min(l + i, LMAX) - 1]          # line 3-4 (window of l_max)
        q = p ** (1 / tau); q = q / q.sum()                                     # line 5
        y = torch.multinomial(q, 1, generator=gen); x = torch.cat([x, y])       # line 5-6
    return x[l:]
runs = {}
for kind, eta in (("alg13", 3e-4), ("alg13", 1e-3), ("alg13", 3e-3), ("adam", 1e-3)):
    th_k, r = train(kind, eta); runs[f"{kind}_{eta}"] = (th_k, r)
best13 = min((k for k in runs if k.startswith("alg13")), key=lambda k: runs[k][1]["curve"][-1][1] if runs[k][1]["curve"][-1][1] is not None else 99)
tha = runs["adam_0.001"][0]
uniform_bits = math.log2(NV - 3)
samples = {}
with torch.no_grad():
    prompt = torch.tensor([stoi[c] for c in "Transformers are "], device=dev)
    for tau in (0.05, 0.7, 1.0, 1.6):
        g = torch.Generator(device=dev).manual_seed(5); y = d_inference(prompt, tha, 160, tau, g)
        samples[str(tau)] = "".join(itos.get(int(i), "?") for i in y)
        print("SAMPLE", tau, repr(samples[str(tau)][:120]), flush=True)
    # attention maps of the Adam model on one validation chunk (first 48 characters)
    xa = VAL[0][:48]; Xa = token_embedding(xa, tha["We"]) + positional_embedding(torch.arange(48, device=dev), tha["Wp"]); maps = []
    tt = torch.arange(48, device=dev); m = tt[:, None] <= tt[None, :]
    for b in tha["blocks"]:
        Xt = layer_norm(Xa, b["g1"], b["b1"]); hm = []
        for h in b["W"]["h"]:
            Q = h[0] @ Xt + h[1][:, None]; K = h[2] @ Xt + h[3][:, None]; S = (K.T @ Q).masked_fill(~m, float("-inf"))
            hm.append(torch.softmax(S / math.sqrt(DATTN), 0).T.cpu().numpy().round(3).tolist())   # rows = query t_x
        maps.append(hm)
        Xa = Xa + mh_attention(Xt, Xt, b["W"], m); Xt = layer_norm(Xa, b["g2"], b["b2"]); Xa = Xa + b["Wm2"] @ F.gelu(b["Wm1"] @ Xt + b["bm1"][:, None]) + b["bm2"][:, None]
    att_text = "".join(itos[int(i)] for i in xa)
res = dict(n_chars=len(TEXT), vocab=NV, hp=dict(lmax=LMAX, L=L, H=H, de=DE, dmlp=DMLP), n_params=n_params, formula=formula, core_lines=core_lines,
           sdpa_diff=sdpa_diff, causal_before=causal_before, causal_after=causal_after, n_train_chunks=len(tr_starts), n_val_chunks=len(val_starts),
           uniform_bits=uniform_bits, runs={k: v[1] for k, v in runs.items()}, best_alg13=best13, samples=samples, att_text=att_text, att=maps,
           train_bits_adam=None, gpu=torch.cuda.get_device_name(0))
res["train_bits_adam"] = runs["adam_0.001"][1]["train_bits"]; res["split"] = "blocks of 2048 chars, every 10th held out (%d of %d blocks)" % (len(val_blocks), nb)
print("RESULT train bits adam", res["train_bits_adam"], "uniform", round(uniform_bits, 3), flush=True)
pathlib.Path("out").mkdir(exist_ok=True); pathlib.Path("out/result.json").write_text(json.dumps(res))
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="out/result.json", path_in_repo="formalalgo/exp2/result.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
print("UPLOADED", flush=True)
