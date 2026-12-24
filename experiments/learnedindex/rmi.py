"""Two-stage recursive model index (Kraska et al., Sec. 3.2) on lognormal keys (mu=0, sigma=2, scaled to 1B, kept as decimals; Sec. 3.7.1).
1M unique keys here, the paper used 190M. Stage 1: one hidden layer of 8 tanh units on log key, output layer solved by least squares (the paper: small nets, 0-2 hidden layers, ReLU). Stage 2: straight lines."""
import json, numpy as np
rng = np.random.default_rng(1712); N = 1_000_000
x = np.unique(rng.lognormal(0, 2, N + 1000)); x = np.sort(rng.choice(x, N, replace=False)); x = x / x.max() * 1e9; pool = N; y = np.arange(N, dtype=np.float64)
lx = np.log(x); L = (lx - lx.mean()) / lx.std(); F = np.c_[np.ones(N), np.tanh(L[:, None] - np.linspace(-3, 3, 8)[None, :])]
def ls(A, b): return np.linalg.lstsq(A, b, rcond=None)[0]
one = ls(np.c_[np.ones(N), x / 1e9], y); e1 = np.abs(np.c_[np.ones(N), x / 1e9] @ one - y)
w = ls(F, y); top = np.clip(F @ w, 0, N - 1); et = np.abs(top - y)
out = {"N": N, "pool": pool, "single_line": {"mean": e1.mean(), "max": e1.max()}, "stage1_only": {"mean": et.mean(), "max": et.max()}, "rmi": {}}
def fit(M):
    k = np.minimum((top * M / N).astype(int), M - 1); n = np.bincount(k, minlength=M).astype(float)
    s = lambda v: np.bincount(k, v, minlength=M)
    nn = np.maximum(n, 1); mx, my = s(x) / nn, s(y) / nn
    sxx = s((x - mx[k]) ** 2); sxy = s((x - mx[k]) * (y - my[k]))
    a = np.where(sxx > 0, sxy / np.where(sxx > 0, sxx, 1), 0); p = a[k] * (x - mx[k]) + my[k]
    return k, a, mx, my, p, n
for M in (1, 10, 100, 1000, 10000):
    k, a, mx, my, p, n = fit(M); r = np.abs(p - y); lo = np.zeros(M); hi = np.zeros(M)
    np.minimum.at(lo, k, y - p); np.maximum.at(hi, k, y - p); win = (hi - lo)[k] + 1
    q = np.clip(np.rint(p), 0, N - 1); ok = bool(np.all((y >= p + lo[k] - 1e-6) & (y <= p + hi[k] + 1e-6)))
    out["rmi"][M] = dict(mean=r.mean(), p99=float(np.quantile(r, .99)), median=float(np.median(r)), max=r.max(), mean_window=win.mean(), median_window=float(np.median(win)), empty=int((n == 0).sum()), all_found=ok)
json.dump(out, open("sim/results.json", "w"), indent=1); print(json.dumps(out, indent=1))
# data for visuals: CDF over log key, 24 experts lines, one zoom
g = np.linspace(0, N - 1, 400).astype(int)
k, a, mx, my, p, n = fit(24); seg = []
for j in range(24):
    i = np.where(k == j)[0]
    if len(i): seg.append([int(i[0]), int(i[-1]), float(x[i[0]]), float(x[i[-1]]), float(p[i[0]]), float(p[i[-1]]), float(np.abs(p[i] - i).mean()), float(a[j]), float(mx[j]), float(my[j])])
z = 500_000
import json as _j
json.dump({"line": [float(one[0]), float(one[1])], "cdf": [[float(x[i]), int(i)] for i in g], "seg24": seg, "fine": [[float(x[i]), int(i)] for i in np.unique(np.r_[np.linspace(0, N-1, 1500).astype(int), np.searchsorted(x, np.exp(np.linspace(np.log(x[0]), np.log(x[-1]), 600))).clip(0, N-1)])], "zoom": [float(v - x[z]) for v in x[z:z + 60]], "stage1": [[float(x[i]), float(top[i])] for i in g]}, open("sim/visual.json", "w"))
