"""Deep Q-learning (Mnih et al. 2013) on three small pixel games, many independent agents at once on one GPU.
Same net shape as the paper (16 8x8/4, 32 4x4/2, 256), replay memory, last 4 frames, no target net (the 2013 paper has none), RMSProp, batch 32,
exploration 1 -> 0.1 over the first tenth of training. Each agent has its own single game, own net and own memory: nothing is shared.
  python dqn_exp.py time            speed test
  python dqn_exp.py run STEPS OUT   full run"""
import sys, time, json, math, pathlib, torch, torch.nn.functional as F
D = "cuda"; S = 40; torch.backends.cudnn.benchmark = True
R = lambda lo, hi, n: torch.randint(lo, hi, (n,), device=DE)
DE = "cuda"; GR = {v: torch.meshgrid(torch.arange(S, device=v), torch.arange(S, device=v), indexing="ij") for v in ("cuda", "cpu")}; torch.set_num_threads(2)   # DE: where the games run (CPU for the few training games, GPU for the many test games)
box = lambda x, y, w, h: (GR[DE][1] >= x[:, None, None]) & (GR[DE][1] < (x + w)[:, None, None]) & (GR[DE][0] >= y[:, None, None]) & (GR[DE][0] < (y + h)[:, None, None])

class Breaker:                       # 24 bricks, +1 each; missing the ball ends the game
    name = "breaker"
    def __init__(s, n): s.n = n; s.px = R(0, 34, n); s.x = R(2, 36, n); s.y = R(14, 20, n); s.vx = R(0, 4, n); s.vy = torch.full((n,), 2, device=DE); s.b = torch.ones(n, 3, 8, dtype=torch.bool, device=DE); s.VX = torch.tensor([-2, -1, 1, 2], device=DE); s.vx = s.VX[s.vx]
    def reset(s, m):
        f = Breaker(s.n)
        for k in ("px", "x", "y", "vx", "vy"): setattr(s, k, torch.where(m, getattr(f, k), getattr(s, k)))
        s.b = torch.where(m[:, None, None], f.b, s.b)
    def draw(s):
        img = (box(s.px, torch.full_like(s.px, 37), 7, 2) * 180 + box(s.x, s.y, 2, 2) * 255); br = s.b.repeat_interleave(2, 1).repeat_interleave(5, 2)
        img[:, 5:11] = torch.maximum(img[:, 5:11], br * torch.tensor([110, 110, 135, 135, 160, 160], device=DE)[None, :, None]); return img.clamp(0, 255).to(torch.uint8)
    def step(s, a):
        s.px = (s.px + (a - 1) * 3).clamp(0, S - 7); x = s.x + s.vx; f = (x < 0) | (x > S - 2); s.vx = torch.where(f, -s.vx, s.vx); x = torch.where(x < 0, -x, torch.where(x > S - 2, 2 * (S - 2) - x, x))
        y = s.y + s.vy; t = y < 0; y = torch.where(t, -y, y); s.vy = torch.where(t, -s.vy, s.vy); i = torch.arange(s.n, device=DE)
        r, c = (y - 5) // 2, ((x + 1) // 5).clamp(0, 7); inb = (y >= 5) & (y < 11); hit = inb & s.b[i, r.clamp(0, 2), c]; s.b[i[hit], r[hit], c[hit]] = False; s.vy = torch.where(hit, -s.vy, s.vy); y = torch.where(hit, s.y, y)
        pad = (y >= 35) & (s.vy > 0); on = pad & (x + 1 >= s.px) & (x <= s.px + 6); z = ((x - s.px + 1) * 4 // 8).clamp(0, 3); s.vx = torch.where(on, s.VX[z], s.vx); s.vy = torch.where(on, -s.vy, s.vy); y = torch.where(on, torch.full_like(y, 35), y); s.x, s.y = x, y
        e = ~s.b.flatten(1).any(1) & (s.y > 14); s.b = s.b | e[:, None, None]; return hit.float(), pad & ~on
    def oracle(s): d = s.x - (s.px + 2 + (torch.arange(s.n, device=DE) % 3)); return (torch.sign(d) * (d.abs() > 1)).long() + 1

class Catch:                         # ten falling balls, +1 caught, -1 missed
    name = "catch"
    def __init__(s, n): s.n = n; s.px = R(0, 34, n); s.x = R(0, 39, n); s.y = torch.zeros(n, device=DE).long(); s.vx = R(-1, 2, n); s.k = torch.zeros(n, device=DE).long()
    def reset(s, m):
        f = Catch(s.n)
        for k in ("px", "x", "y", "vx", "k"): setattr(s, k, torch.where(m, getattr(f, k), getattr(s, k)))
    def draw(s): return (box(s.px, torch.full_like(s.px, 37), 7, 2) * 180 + box(s.x, s.y, 2, 2) * 255).clamp(0, 255).to(torch.uint8)
    def step(s, a):
        s.px = (s.px + (a - 1) * 2).clamp(0, S - 7); x = s.x + s.vx; s.vx = torch.where((x < 0) | (x > S - 2), -s.vx, s.vx); s.x = x.clamp(0, S - 2); s.y = s.y + 2
        e = s.y >= 36; on = (s.x + 1 >= s.px) & (s.x <= s.px + 6); r = e.float() * (on.float() * 2 - 1); s.k = s.k + e; f = Catch(s.n); s.x = torch.where(e, f.x, s.x); s.vx = torch.where(e, f.vx, s.vx); s.y = torch.where(e, f.y, s.y); return r, s.k >= 10
    def oracle(s): d = s.x - (s.px + 3); return (torch.sign(d) * (d.abs() > 1)).long() + 1

class Gates:                         # fly through gaps, +1 per gate; a crash ends the game
    name = "gates"
    def __init__(s, n): s.n = n; s.px = R(0, 36, n); s.y = torch.full((n,), 6, device=DE); s.g = R(0, 31, n); s.h = R(0, 31, n)
    def reset(s, m):
        f = Gates(s.n)
        for k in ("px", "y", "g", "h"): setattr(s, k, torch.where(m, getattr(f, k), getattr(s, k)))
    def draw(s):
        w = lambda y, g: (GR[DE][0] >= y[:, None, None]) & (GR[DE][0] < (y + 2)[:, None, None]) & ~((GR[DE][1] >= g[:, None, None]) & (GR[DE][1] < (g + 9)[:, None, None]))
        return ((w(s.y, s.g) | w(s.y - 20, s.h)) * 130 + box(s.px, torch.full_like(s.px, 34), 4, 4) * 125).clamp(0, 255).to(torch.uint8)
    def step(s, a):
        s.px = (s.px + (a - 1) * 2).clamp(0, S - 4); s.y = s.y + 1; ov = (s.y + 1 >= 34) & (s.y < 38); ok = (s.px >= s.g) & (s.px + 4 <= s.g + 9); d = ov & ~ok; p = (s.y >= 38) & ~d
        s.y = torch.where(p, s.y - 20, s.y); s.g = torch.where(p, s.h, s.g); s.h = torch.where(p, R(0, 31, s.n), s.h); return p.float(), d
    def oracle(s): d = s.g + 2 - s.px; return (torch.sign(d) * (d.abs() > 1)).long() + 1

GAMES = {g.name: g for g in (Breaker, Catch, Gates)}
# condition: game, memory size, sampling ("mem" = random from memory, "last" = the newest 32 steps), frames seen
COND = {"full": ("breaker", 60000, "mem", 4), "no memory": ("breaker", 60000, "last", 4), "small memory": ("breaker", 1000, "mem", 4), "one frame": ("breaker", 60000, "mem", 1), "catch": ("catch", 60000, "mem", 4), "gates": ("gates", 60000, "mem", 4)}
# second run: game, memory, sampling, frames, learning-rate factor, target net (the 2015 fix: targets from a copy refreshed every 1000 steps)
if len(sys.argv) > 4 and sys.argv[4] == "2":
    COND = {"full": ("breaker", 60000, "mem", 4, 1, 0), "target": ("breaker", 60000, "mem", 4, 1, 1), "low lr": ("breaker", 60000, "mem", 4, .25, 0), "low lr + target": ("breaker", 60000, "mem", 4, .25, 1),
            "one frame, low lr + target": ("breaker", 60000, "mem", 1, .25, 1), "no memory, low lr + target": ("breaker", 60000, "last", 4, .25, 1), "no memory, lr / 16": ("breaker", 60000, "last", 4, 1 / 16, 0)}
SEEDS = 4; BS = 32; GAMMA = .99; LR = 2.5e-4

class Nets:
    def __init__(s, K, seed=0):
        torch.manual_seed(seed); s.K = K; s.p = []
        for i, o in ((256, 16), (256, 32), (512, 256), (256, 3)): s.p += [(torch.rand(K, i, o, device=D) * 2 - 1) / math.sqrt(i), torch.zeros(K, 1, o, device=D)]
        for q in s.p: q.requires_grad_()
    def __call__(s, x, p=None):              # x: K, B, 4, S, S uint8 -> K, B, 3
        K, B = x.shape[:2]; p = p or s.p; x = F.pad(x, (2, 2, 2, 2)); h = x.unfold(3, 8, 4).unfold(4, 8, 4).permute(0, 1, 3, 4, 2, 5, 6).reshape(K, B * 100, 256).float() / 255        # the two convolutions, written as one matrix product per agent
        h = F.relu(torch.baddbmm(p[1], h, p[0])).view(K, B, 10, 10, 16); h = h.unfold(2, 4, 2).unfold(3, 4, 2).reshape(K, B * 16, 256); h = F.relu(torch.baddbmm(p[3], h, p[2])).view(K, B, 512)
        return torch.bmm(F.relu(torch.bmm(h, p[4]) + p[5]), p[6]) + p[7]

class Bank:                          # one game per slot, slots of the same game stepped together
    def __init__(s, names, per=1, dev="cuda"):
        global DE; DE = s.dev = dev; s.per = per; s.g = [(GAMES[g], torch.tensor([i for i, n in enumerate(names) if n == g], device=dev)) for g in GAMES if g in names]; s.K = len(names); s.e = [c(len(ix) * per) for c, ix in s.g]
    def draw(s):
        global DE; DE = s.dev; o = torch.zeros(s.K, s.per, S, S, dtype=torch.uint8, device=DE)
        for (c, ix), e in zip(s.g, s.e): o[ix] = e.draw().view(len(ix), s.per, S, S)
        return o.to(D)
    def step(s, a, reset=True):
        global DE; DE = s.dev; a = a.to(DE); r = torch.zeros(s.K, s.per, device=DE); d = torch.zeros(s.K, s.per, dtype=torch.bool, device=DE)
        for (c, ix), e in zip(s.g, s.e): q, z = e.step(a[ix].reshape(-1)); r[ix] = q.view(len(ix), s.per); d[ix] = z.view(len(ix), s.per); reset and e.reset(z)
        return r.to(D), d.to(D)
    def oracle(s):
        global DE; DE = s.dev; a = torch.zeros(s.K, s.per, dtype=torch.long, device=DE)
        for (c, ix), e in zip(s.g, s.e): a[ix] = e.oracle().view(len(ix), s.per)
        return a.to(D)

@torch.no_grad()
def evaluate(pol, names, frames, per=24, steps=1500, eps=.05):    # score of the first finished game (or 1500 steps)
    b = Bank(names, per); f = b.draw(); st = f[:, :, None].repeat(1, 1, 4, 1, 1); tot = torch.zeros(b.K, per, device=D); live = torch.ones(b.K, per, dtype=torch.bool, device=D); one = (frames == 1)[:, None, None, None, None]
    for t in range(steps):
        a = pol(torch.where(one, st[:, :, -1:], st), b); a = torch.where(torch.rand(b.K, per, device=D) < eps, torch.randint(0, 3, (b.K, per), device=D), a); r, d = b.step(a); tot += r * live; live &= ~d
        if t % 50 == 49 and not live.any(): break
        st = torch.cat([st[:, :, 1:], b.draw()[:, :, None]], 2)
    return tot

def main(steps, out):
    ag = [(c, s) for c in COND for s in range(SEEDS)]; K = len(ag); names = [COND[c][0] for c, _ in ag]; cap = 60000; net = Nets(K, len(sys.argv) > 4 and 100 or 0); tgt = [q.detach().clone() for q in net.p]; ext = [(COND[c] + (1, 0))[4:6] for c, _ in ag]; LF = torch.tensor([e[0] for e in ext], device=D, dtype=torch.float)[:, None, None]; TG = torch.tensor([bool(e[1]) for e in ext], device=D)[:, None, None]; two = bool(TG.any()); slow = bool((LF < 1).any()); snaps = {}; opt = torch.optim.RMSprop(net.p, lr=LR, alpha=.95, eps=.01, centered=True)
    msize = torch.tensor([COND[c][1] for c, _ in ag], device=D); last = torch.tensor([COND[c][2] == "last" for c, _ in ag], device=D); frames = torch.tensor([COND[c][3] for c, _ in ag], device=D)
    M = torch.zeros(K, cap, S, S, dtype=torch.uint8, device=D); A = torch.zeros(K, cap, dtype=torch.long, device=D); RW = torch.zeros(K, cap, device=D); DN = torch.zeros(K, cap, dtype=torch.bool, device=D); AGE = torch.zeros(K, cap, dtype=torch.long, device=D)
    kk = torch.arange(K, device=D)[:, None, None]; off = torch.arange(3, -1, -1, device=D)
    def stack(ix): j = torch.minimum(torch.minimum(off[None, None], AGE[kk[..., 0], ix][..., None]), (frames - 1)[:, None, None]); j = torch.where((frames == 1)[:, None, None], 0, j); return M[kk, (ix[..., None] - j) % cap]
    env = Bank(names, dev="cpu"); age = torch.zeros(K, dtype=torch.long, device=D); hold = None; log = []; t0 = time.time(); warm = 1000
    for t in range(steps):
        i = t % cap; M[:, i] = env.draw()[:, 0]; AGE[:, i] = age; eps = max(.1, 1 - .9 * t / (steps * .1)); ix = torch.full((K, 1), i, device=D)
        with torch.no_grad(): a = net(stack(ix))[:, 0].argmax(1)
        a = torch.where(torch.rand(K, device=D) < eps, torch.randint(0, 3, (K,), device=D), a); r, d = env.step(a[:, None]); r, d = r[:, 0], d[:, 0]; A[:, i] = a; RW[:, i] = r.clamp(-1, 1); DN[:, i] = d; age = torch.where(d, 0, age + 1)
        if t == 1000 or (hold is None and t > 1000): hold = stack(torch.randint(4, 1000, (K, 128), device=D)).clone()     # fixed states from random play
        if t >= warm:
            back = 1 + (torch.rand(K, BS, device=D) * torch.minimum(msize, torch.tensor(min(t, cap - 5), device=D))[:, None]).long(); back = torch.where(last[:, None], torch.arange(1, BS + 1, device=D)[None], back); j = (t - back) % cap; s0, s1 = stack(j), stack((j + 1) % cap)
            with torch.no_grad(): nq = net(s1); nq = torch.where(TG, net(s1, tgt), nq) if two else nq; y = RW[kk[..., 0], j] + GAMMA * nq.max(2)[0] * ~DN[kk[..., 0], j]
            q = net(s0).gather(2, A[kk[..., 0], j][..., None])[..., 0]; loss = ((y - q).clamp(-1, 1).detach() * -q).sum(); opt.zero_grad(set_to_none=True); loss.backward(); old = [q.detach().clone() for q in net.p] if slow else None; opt.step()
            if slow:
                with torch.no_grad(): [q.copy_(o + LF * (q - o)) for q, o in zip(net.p, old)]
            if two and t % 1000 == 0: tgt = [q.detach().clone() for q in net.p]
        if out and t + 1 in (5000, 10000, 20000, 30000, 50000, 70000, 100000, 200000, 300000, 400000): snaps[t + 1] = [q.detach().half().cpu() for q in net.p]
        if out and (t + 1) % (steps // 40) == 0:
            sc = evaluate(lambda s, b: net(s).argmax(2), names, frames); mq = net(hold).max(2)[0].mean(1).detach(); log.append(dict(t=t + 1, score=[round(v, 2) for v in sc.mean(1).tolist()], q=[round(v, 3) for v in mq.tolist()])); print(t + 1, round(time.time() - t0), " ".join(f"{c}:{sc[n * SEEDS:(n + 1) * SEEDS].mean():.1f}" for n, c in enumerate(COND)), flush=True)
    if not out: torch.cuda.synchronize(); print(f"{(time.time() - t0) / steps * 1000:.2f} ms per step, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); return
    fin = evaluate(lambda s, b: net(s).argmax(2), names, frames, per=100); nm = list(GAMES); f4 = torch.full((3,), 4, device=D)
    rnd = evaluate(lambda s, b: torch.randint(0, 3, s.shape[:2], device=D), nm, f4, per=400, eps=0).mean(1); orc = evaluate(lambda s, b: b.oracle(), nm, f4, per=400).mean(1)
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); torch.save(dict(agents=ag, p=[q.detach().cpu() for q in net.p], snaps=snaps), out / "nets.pt")
    (out / "result.json").write_text(json.dumps(dict(steps=steps, agents=ag, final=[round(v, 2) for v in fin.mean(1).tolist()], final_games=[[int(v) for v in r] for r in fin.tolist()], random=dict(zip(nm, rnd.tolist())), follower=dict(zip(nm, orc.tolist())), log=log)))
    for n, c in enumerate(COND): print(c, [round(v, 1) for v in fin[n * SEEDS:(n + 1) * SEEDS].mean(1).tolist()])
    print("random", rnd.tolist(), "follower", orc.tolist())

if __name__ == "__main__":
    if sys.argv[1] == "time":
        nm = list(GAMES); f4 = torch.full((3,), 4, device=D)
        print("random", nm, evaluate(lambda s, b: torch.randint(0, 3, s.shape[:2], device=D), nm, f4, per=200, eps=0).mean(1).tolist()); print("follower", evaluate(lambda s, b: b.oracle(), nm, f4, per=200).mean(1).tolist()); main(3000, None)
    else: main(int(sys.argv[2]), sys.argv[3])
