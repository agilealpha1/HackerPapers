"""A miniature MuZero (Schrittwieser et al. 2019) on random 7x7 mazes — our own test, not from the paper.

Environment: 7x7 grid, one fixed wall layout (never given to the model as rules), random start and goal with a shortest path of 3..10 steps (BFS-checked).
Observation: 3 planes (walls, agent, goal). Actions: up/down/left/right (walking into a wall = stay).
Reward +1 on reaching the goal (episode ends), 0 otherwise; at most 40 steps; discount 0.9.

MuZero (Sec. 3, App. B/G): representation h(obs) -> s0, dynamics g(s, a) -> r, s', prediction f(s) -> p, v.
MCTS with pUCT (c1 = 1.25, c2 = 19652) and min-max normalized Q; Dirichlet noise at the root while acting.
Training: unroll K = 5, n-step value targets (n = 10) bootstrapped from the search value, policy target = visit
distribution, reward target = observed reward, loss scaled by 1/K, dynamics gradient scaled by 1/2, hidden state
min-max scaled to [0, 1]. The model is never told the rules: walls, the goal or what an action does.

Experiments (sim/result.json):
  A  "learned model vs real rules" (paper Fig. 3A): the trained network evaluated with MCTS that steps either
     its own dynamics g or the real maze simulator (AlphaZero style), for 1..64 simulations per move.
  B  "search during training" (paper Fig. 3D): training curves for 2, 8 and 32 simulations per move.
usage: python muzero_exp.py [--quick] [--sims 2,8,32] [--evalonly]"""
import json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

QUICK = "--quick" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N, A, MAXT, GAMMA = 7, 4, 40, 0.9
CFG = dict(rounds=260, envs=128, K=5, nstep=10, batch=256, updates_per_round=24, lr=1e-3, hid=16, buf_games=6000,
           test=500, eval_sims=[1, 2, 4, 8, 16, 32, 64], train_sims=[2, 8, 32], eval_every=20)
if QUICK: CFG.update(rounds=6, envs=16, updates_per_round=4, test=40, eval_sims=[1, 8], train_sims=[4], eval_every=3)
for _a in sys.argv:
    if _a.startswith("--set="): _k, _v = _a[6:].split("="); CFG[_k] = json.loads(_v)
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("sim")
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


# ---------------- environment ----------------
def bfs(walls, s):
    d = {s: 0}; q = [s]
    while q:
        u = q.pop(0)
        for dy, dx in DIRS:
            v = (u[0] + dy, u[1] + dx)
            if 0 <= v[0] < N and 0 <= v[1] < N and not walls[v] and v not in d: d[v] = d[u] + 1; q.append(v)
    return d


def fixed_walls():
    """one wall layout for every episode (the model is still never told where the walls are); all free cells connected"""
    r = np.random.default_rng(7)
    while True:
        w = r.random((N, N)) < .27; free = [(y, x) for y in range(N) for x in range(N) if not w[y, x]]
        if len(bfs(w, free[0])) == len(free) and len(free) >= 34: return w


WALLS = None


def make_maze(rng):
    global WALLS
    if WALLS is None: WALLS = fixed_walls()
    while True:
        walls = WALLS
        free = [(y, x) for y in range(N) for x in range(N) if not walls[y, x]]
        s = free[rng.integers(len(free))]; g = free[rng.integers(len(free))]
        d = bfs(walls, s).get(g)
        if d is not None and 3 <= d <= 10: return dict(walls=walls, start=s, goal=g, opt=d)


def obs_of(m, pos):
    o = np.zeros((3, N, N), np.float32); o[0] = m["walls"]; o[1][pos] = 1; o[2][m["goal"]] = 1; return o


def step(m, pos, a):
    v = (pos[0] + DIRS[a][0], pos[1] + DIRS[a][1])
    if not (0 <= v[0] < N and 0 <= v[1] < N) or m["walls"][v]: v = pos
    done = v == m["goal"]
    return v, (1.0 if done else 0.0), done


# ---------------- network ----------------
class Res(nn.Module):
    def __init__(s, c): super().__init__(); s.a, s.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
    def forward(s, x): return F.relu(x + s.b(F.relu(s.a(x))))


class Net(nn.Module):
    """conv + residual, as in the paper (App. F) but tiny: hidden state = H planes of 7x7; actions enter the dynamics
    as one-hot planes stacked onto the hidden state (App. E)"""
    def __init__(s, H, C=64):
        super().__init__(); s.H = H
        s.h = nn.Sequential(nn.Conv2d(3, C, 3, padding=1), nn.ReLU(), Res(C), Res(C), nn.Conv2d(C, H, 1))
        s.g = nn.Sequential(nn.Conv2d(H + A, C, 3, padding=1), nn.ReLU(), Res(C), Res(C))
        s.g_s = nn.Conv2d(C, H, 1); s.g_r = nn.Sequential(nn.Conv2d(C, 2, 1), nn.Flatten(), nn.Linear(2 * N * N, 1))
        s.f = nn.Sequential(nn.Conv2d(H, C, 3, padding=1), nn.ReLU(), Res(C))
        s.f_p = nn.Sequential(nn.Conv2d(C, 2, 1), nn.Flatten(), nn.Linear(2 * N * N, A))
        s.f_v = nn.Sequential(nn.Conv2d(C, 1, 1), nn.Flatten(), nn.Linear(N * N, 64), nn.ReLU(), nn.Linear(64, 1))

    @staticmethod
    def scale(x):   # App. G: hidden state min-max scaled to [0, 1]
        f = x.flatten(1); mn, mx = f.min(1)[0], f.max(1)[0]
        return (x - mn[:, None, None, None]) / (mx - mn + 1e-5)[:, None, None, None]

    def represent(s, o): return s.scale(s.h(o))

    def dynamics(s, x, a):
        ap = F.one_hot(a, A).float()[:, :, None, None].expand(-1, -1, N, N)
        z = s.g(torch.cat([x, ap], 1)); return s.g_r(z).squeeze(1), s.scale(s.g_s(z))

    def predict(s, x):
        z = s.f(x); return s.f_p(z), torch.tanh(s.f_v(z)).squeeze(1)


# ---------------- batched MCTS (App. B) ----------------
class Node:
    __slots__ = ("prior", "N", "W", "r", "kids", "hid", "pos", "term")
    def __init__(s, prior): s.prior, s.N, s.W, s.r, s.kids, s.hid, s.pos, s.term = prior, 0, 0.0, 0.0, None, None, None, False
    def q(s): return s.W / s.N if s.N else 0.0


class MinMax:
    def __init__(s): s.lo, s.hi = float("inf"), -float("inf")
    def up(s, v): s.lo, s.hi = min(s.lo, v), max(s.hi, v)
    def norm(s, v): return (v - s.lo) / (s.hi - s.lo) if s.hi > s.lo else v   # App. B Eq. 5


def ucb(par, ch, mm):
    c = 1.25 + math.log((par.N + 19652 + 1) / 19652)
    pb = ch.prior * math.sqrt(par.N + 1) / (1 + ch.N) * c
    return pb + (mm.norm(ch.r + GAMMA * ch.q()) if ch.N else 0.0)


@torch.no_grad()
def mcts(net, mazes, poss, sims, real=False, noise=False, rng=None):
    """one search per env; returns visit distributions (B, A) and root values. real=True: AlphaZero-style search on
    the true maze simulator (transitions + rewards from the rules, priors/values from f(h(obs)))"""
    B = len(mazes)
    o = torch.tensor(np.stack([obs_of(m, p) for m, p in zip(mazes, poss)]), device=DEV)
    s0 = net.represent(o); lg, v0 = net.predict(s0); pr = F.softmax(lg, 1).cpu().numpy()
    roots, mms = [], []
    for i in range(B):
        p = pr[i]
        if noise: p = .75 * p + .25 * rng.dirichlet([.3] * A)
        r = Node(1.0); r.hid = s0[i]; r.pos = poss[i]; r.kids = [Node(float(p[a])) for a in range(A)]; r.N = 0
        roots.append(r); mms.append(MinMax())
    for _ in range(sims):
        paths, leaves = [], []
        for i in range(B):
            n, path = roots[i], [roots[i]]
            while n.kids is not None and not n.term:
                a = max(range(A), key=lambda a: ucb(n, n.kids[a], mms[i]) + 1e-6 * random.random()); n = n.kids[a]; path.append(n)
                if n.kids is None: break
            paths.append(path); leaves.append(n)
        # expand: parents' hidden states + actions
        par = [p[-2] for p in paths]; acts = [p[-2].kids.index(p[-1]) for p in paths]
        if real:
            newpos, rew, done = zip(*[step(m, pp.pos, a) for m, pp, a in zip(mazes, par, acts)])
            o = torch.tensor(np.stack([obs_of(m, q) for m, q in zip(mazes, newpos)]), device=DEV)
            hs = net.represent(o); lg, vv = net.predict(hs); rr = list(rew)
        else:
            hp = torch.stack([pp.hid for pp in par]); at = torch.tensor(acts, device=DEV)
            r_, hs = net.dynamics(hp, at); lg, vv = net.predict(hs); rr = r_.tolist(); done = [False] * B; newpos = [None] * B
        pl = F.softmax(lg, 1).cpu().numpy(); vl = vv.tolist()
        for i in range(B):
            n = leaves[i]
            if n.kids is None and not n.term:
                n.r, n.hid, n.pos, n.term = rr[i], hs[i], newpos[i], done[i]
                n.kids = None if done[i] else [Node(float(pl[i][a])) for a in range(A)]
                val = 0.0 if done[i] else vl[i]
            else: val = 0.0
            g = val                                   # Eq. 3-4 backup with intermediate rewards
            for nd in reversed(paths[i]):
                nd.W += g; nd.N += 1
                if nd is not roots[i]: mms[i].up(nd.r + GAMMA * nd.q())
                g = nd.r + GAMMA * g
    vis = np.array([[ch.N for ch in r.kids] for r in roots], np.float32)
    return vis / vis.sum(1, keepdims=True).clip(1), np.array([r.q() for r in roots])


# ---------------- self-play, replay, training ----------------
def play(net, mazes, sims, rng, temp=1.0):
    B = len(mazes); pos = [m["start"] for m in mazes]; alive = [True] * B
    tr = [dict(maze=m, acts=[], rews=[], pis=[], vals=[], pos=[]) for m in mazes]
    for t in range(MAXT):
        idx = [i for i in range(B) if alive[i]]
        if not idx: break
        pi, v = mcts(net, [mazes[i] for i in idx], [pos[i] for i in idx], sims, noise=True, rng=rng)
        for j, i in enumerate(idx):
            p = pi[j] ** (1 / temp); p /= p.sum(); a = int(rng.choice(A, p=p))
            tr[i]["pos"].append(pos[i]); tr[i]["pis"].append(pi[j]); tr[i]["vals"].append(float(v[j])); tr[i]["acts"].append(a)
            pos[i], r, d = step(mazes[i], pos[i], a); tr[i]["rews"].append(r)
            if d: alive[i] = False
    return tr


def sample(buf, n, K, rng):
    O, AC, TR, TV, TP, MS = [], [], [], [], [], []
    for _ in range(n):
        g = buf[rng.integers(len(buf))]; T = len(g["acts"]); t = int(rng.integers(T))
        O.append(obs_of(g["maze"], g["pos"][t])); acts, rr, vv, pp, ms = [], [], [], [], []
        for k in range(K + 1):
            u = t + k
            if u < T:   # n-step target bootstrapped from the search value (Sec. 3)
                z = sum(GAMMA ** j * g["rews"][u + j] for j in range(min(CFG["nstep"], T - u)))
                if u + CFG["nstep"] < T: z += GAMMA ** CFG["nstep"] * g["vals"][u + CFG["nstep"]]
                vv.append(z); pp.append(g["pis"][u]); ms.append(1.0)
            else: vv.append(0.0); pp.append(np.full(A, 1 / A, np.float32)); ms.append(0.0)   # absorbing state past the end
            if k < K:
                acts.append(g["acts"][u] if u < T else int(rng.integers(A))); rr.append(g["rews"][u] if u < T else 0.0)
        AC.append(acts); TR.append(rr); TV.append(vv); TP.append(np.stack(pp)); MS.append(ms)
    f = lambda x: torch.tensor(np.array(x), device=DEV, dtype=torch.float32)
    return f(O), torch.tensor(AC, device=DEV), f(TR), f(TV), f(np.stack(TP)), f(MS)


def update(net, opt, buf, rng):
    K = CFG["K"]; O, AC, TR, TV, TP, MS = sample(buf, CFG["batch"], K, rng)
    x = net.represent(O); lg, v = net.predict(x)
    loss = F.mse_loss(v, TV[:, 0]) + -(TP[:, 0] * F.log_softmax(lg, 1)).sum(1).mean()
    for k in range(1, K + 1):
        r, x = net.dynamics(x, AC[:, k - 1]); x.register_hook(lambda g: g * .5)   # App. G: scale dynamics gradient
        lg, v = net.predict(x)
        lk = F.mse_loss(r, TR[:, k - 1]) + F.mse_loss(v, TV[:, k]) + -(TP[:, k] * F.log_softmax(lg, 1)).sum(1).mean()
        loss = loss + lk / K
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); return loss.item()


@torch.no_grad()
def evaluate(net, tests, sims, real=False):
    """greedy (argmax visits) play on fixed test mazes: success rate and steps / shortest path"""
    B = len(tests); pos = [m["start"] for m in tests]; alive = [True] * B; steps = [MAXT] * B
    for t in range(MAXT):
        idx = [i for i in range(B) if alive[i]]
        if not idx: break
        pi, _ = mcts(net, [tests[i] for i in idx], [pos[i] for i in idx], sims, real=real)
        for j, i in enumerate(idx):
            pos[i], r, d = step(tests[i], pos[i], int(pi[j].argmax()))
            if d: alive[i] = False; steps[i] = t + 1
    succ = [not a for a in alive]
    return dict(success=round(100 * float(np.mean(succ)), 1),
                ratio=round(float(np.mean([steps[i] / tests[i]["opt"] for i in range(B) if succ[i]])) if any(succ) else 0.0, 3))


def run(train_sims, tests, log, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(CFG["hid"]).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    buf, curve, t0 = [], [], time.time()
    for rd in range(CFG["rounds"]):
        net.eval(); temp = 1.0 if rd < CFG["rounds"] * .5 else .5 if rd < CFG["rounds"] * .75 else .25   # App. D schedule
        games = play(net, [make_maze(rng) for _ in range(CFG["envs"])], train_sims, rng, temp)
        buf = (buf + games)[-CFG["buf_games"]:]; sp = np.mean([g["rews"][-1] == 1 for g in games])
        net.train(); ls = [update(net, opt, buf, rng) for _ in range(CFG["updates_per_round"])]
        if (rd + 1) % CFG["eval_every"] == 0 or rd == CFG["rounds"] - 1:
            net.eval(); e = evaluate(net, tests[:200], 8)   # the paper's Fig. 3D: all evaluated at one search size
            curve.append(dict(round=rd + 1, games=(rd + 1) * CFG["envs"], **e))
            log(f"sims{train_sims} round {rd + 1} loss {np.mean(ls):.3f} selfplay {sp:.2f} eval@8 {e} {time.time() - t0:.0f}s")
    return net, curve, time.time() - t0


def main():
    out = OUT; out.mkdir(parents=True, exist_ok=True); logf = open(out / ("quick.log" if QUICK else "exp.log"), "a", encoding="utf-8")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    if "--sims" in sys.argv: CFG["train_sims"] = [int(x) for x in sys.argv[sys.argv.index("--sims") + 1].split(",")]
    trng = np.random.default_rng(12345); tests = [make_maze(trng) for _ in range(CFG["test"])]
    log(f"device {DEV} cfg {json.dumps(CFG)} test opt mean {np.mean([m['opt'] for m in tests]):.2f}")
    res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() and not QUICK else {}
    res.setdefault("B", {}); res["cfg"] = CFG
    main_sims = 8 if 8 in CFG["train_sims"] else CFG["train_sims"][0]
    for ts in CFG["train_sims"]:
        if str(ts) in res["B"] and not QUICK and (out / f"net_{ts}.pt").exists(): log(f"skip sims{ts}"); continue
        net, curve, secs = run(ts, tests, log)
        res["B"][str(ts)] = dict(curve=curve, secs=round(secs))
        torch.save(net.state_dict(), out / f"net_{ts}.pt")
        (out / ("quick.json" if QUICK else "result.json")).write_text(json.dumps(res, indent=1))
    if "--noA" in sys.argv: log("DONE"); return
    # A: the main net (trained with main_sims) searched with its learned model vs the real rules
    net = Net(CFG["hid"]).to(DEV); net.load_state_dict(torch.load(out / f"net_{main_sims}.pt")); net.eval()
    res["A"] = dict(trained_sims=main_sims, learned={}, real={})
    for s in CFG["eval_sims"]:
        for mode in ("learned", "real"):
            e = evaluate(net, tests, s, real=mode == "real"); res["A"][mode][str(s)] = e; log(f"A {mode} sims {s}: {e}")
    # one example maze + the learned model's imagined values along the true shortest path (for the film)
    m = tests[0]; res["example"] = dict(walls=m["walls"].astype(int).tolist(), start=m["start"], goal=m["goal"], opt=m["opt"])
    res["n_test"] = len(tests); res["gpu"] = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"
    (out / ("quick.json" if QUICK else "result.json")).write_text(json.dumps(res, indent=1))
    log("DONE")


if __name__ == "__main__":
    main()
