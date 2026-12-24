"""Toy depth test (our own run, not from the paper): fully connected nets, width 32, batch norm + ReLU,
two-layer blocks, SGD with momentum. Plain and residual nets have exactly the same weights count.
Task: tell apart the arms of a noisy 5-arm spiral. Usage: resnet_toy.py <plain|res> <layers> <seed> [surface]"""
import json, sys, os
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
kind, L, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); RES = kind == "res"; W = 32; CL = 5; EPS = 1e-5
STEPS = int(os.environ.get("STEPS", 3000)); LR = float(os.environ.get("LR", 0.1)); BS = 128
g = np.random.default_rng(0)
def spiral(n):
    c = g.integers(0, CL, n); r = np.sqrt(g.random(n)) * 0.95 + 0.05; a = r * 7.0 + c * 2 * np.pi / CL + g.normal(0, 0.10, n)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1).astype(np.float32) * 1.7, c
X, Y = spiral(4000); rs = np.random.default_rng(100 + seed)
blocks = (L - 2) // 2  # L = first layer + 2 per block + last layer
he = lambda i, o: (rs.normal(0, np.sqrt(2 / i), (i, o))).astype(np.float32)
P = [he(2, W)] + [he(W, W) for _ in range(2 * blocks)] + [he(W, CL)]
G1 = [np.ones(W, np.float32) for _ in range(2 * blocks + 1)]; B1 = [np.zeros(W, np.float32) for _ in range(2 * blocks + 1)]; bO = np.zeros(CL, np.float32)
def bn(z, i):
    m = z.mean(0); s = np.sqrt(z.var(0) + EPS); h = (z - m) / s; return h * G1[i] + B1[i], (h, s)
def fwd(x, P, keep=True):
    C = []; z, c = bn(x @ P[0], 0); a = np.maximum(z, 0); C.append((x, z, c))
    for b in range(blocks):
        i = 1 + 2 * b; x0 = a; z1, c1 = bn(a @ P[i], i); a1 = np.maximum(z1, 0); z2, c2 = bn(a1 @ P[i + 1], i + 1); s = z2 + x0 if RES else z2; a = np.maximum(s, 0)
        if keep: C.append((x0, z1, c1, a1, z2, c2, s))
    return a, a @ P[-1] + bO, C
def loss_of(o, y):
    o = o - o.max(1, keepdims=True); p = np.exp(o); p /= p.sum(1, keepdims=True); return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), p
def bbn(d, c, i):
    h, s = c; gg = (d * h).sum(0); gb = d.sum(0); d = d * G1[i]; n = len(d); return (d - d.mean(0) - h * (d * h).mean(0)) / s, gg, gb
V = {}
def upd(name, arr, gr, wd=1e-4):
    v = V.get(name); gr = gr + wd * arr; v = gr if v is None else 0.9 * v + gr; V[name] = v; arr -= lr * v
hist = []; wrong = []
for t in range(STEPS + 1):
    if t % 50 == 0:
        _, o, _ = fwd(X, P, False); l, p = loss_of(o, Y); hist.append([t, round(l, 5), round(100 * float((p.argmax(1) != Y).mean()), 3)])
        wrong.append(''.join('1' if q else '0' for q in (p.argmax(1) != Y)[:900]))
    if t == STEPS: break
    lr = LR * (0.1 if t > STEPS * 0.6 else 1) * (0.1 if t > STEPS * 0.85 else 1)
    k = rs.integers(0, len(X), BS); x, y = X[k], Y[k]; a, o, C = fwd(x, P); _, p = loss_of(o, y); p[np.arange(BS), y] -= 1; p /= BS
    gP = [None] * len(P); gP[-1] = a.T @ p; d = p @ P[-1].T; gN = [None] * len(G1); gbo = p.sum(0)
    for b in reversed(range(blocks)):
        i = 1 + 2 * b; x0, z1, c1, a1, z2, c2, s = C[b + 1]; d = d * (s > 0); e, gg, gb = bbn(d, c2, i + 1); gN[i + 1] = (gg, gb); gP[i + 1] = a1.T @ e
        e = (e @ P[i + 1].T) * (z1 > 0); e, gg, gb = bbn(e, c1, i); gN[i] = (gg, gb); gP[i] = x0.T @ e; e = e @ P[i].T; d = e + d if RES else e
    x0, z, c = C[0]; d = d * (z > 0); e, gg, gb = bbn(d, c, 0); gN[0] = (gg, gb); gP[0] = x0.T @ e
    for i, q in enumerate(gP): upd(("p", i), P[i], q)
    for i, (gg, gb) in enumerate(gN): upd(("g", i), G1[i], gg, 0); upd(("b", i), B1[i], gb, 0)
    upd("bo", bO, gbo, 0)
out = {"wrong": wrong, "pts": [[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(X[:900], Y[:900])], "kind": kind, "layers": L, "seed": seed, "weights": int(sum(q.size for q in P)), "hist": hist}
_, _, C = fwd(X[:1000], P); out["resp"] = [round(float(np.std(q)), 4) for c in C[1:] for q in (c[1], c[4])]
if len(sys.argv) > 4:  # loss surface around the trained weights, directions scaled per neuron (method: Li et al. 2018)
    rd = np.random.default_rng(5); D = []
    for _ in range(2): D.append([(lambda r: r / (np.linalg.norm(r, axis=0) + 1e-9) * np.linalg.norm(q, axis=0))(rd.normal(size=q.shape)).astype(np.float32) for q in P])
    n = 41; ax = np.linspace(-1, 1, n); xs, ys = X[:600], Y[:600]
    out["surf"] = [[round(min(loss_of(fwd(xs, [q + u * a + v * b for q, a, b in zip(P, *D)], False)[1], ys)[0], 99), 4) for u in ax] for v in ax]
json.dump(out, open(f"sim/run_{kind}_{L}_{seed}.json", "w")); print(kind, L, seed, out["weights"], hist[len(hist)//4], hist[-1], flush=True)
