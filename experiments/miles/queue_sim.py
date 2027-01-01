"""Three ways to schedule the same real sessions (sim/sessions.json). Length of a session = the number of tokens it really sampled. 64 places, a step trains on 8 groups of 8.
Simulation: one place writes one token per tick; training one batch takes as long as the fleet needs on average to write one batch, so the two sides are matched."""
import collections, heapq, json, pathlib, random
R = pathlib.Path(__file__).resolve().parent.parent; D = json.loads((R / "sim/sessions.json").read_text(encoding="utf-8"))["rows"]; G = collections.defaultdict(list); [G[r["task"]].append(r["sampled"]) for r in D]; G = [g for g in G.values() if len(g) == 8]
SL, B = 64, 8; mean = sum(map(sum, G)) / len(G) / 8; TR = SL * mean / SL
def order(seed):
    r = random.Random(seed)
    while True:
        k = G[:]; r.shuffle(k); yield from k
def sim(mode, seed, steps=200, keep=0):
    o = order(seed); t = 0.0; busy = 0.0; bars = []; q = []; done = 0; wait = 0.0
    if mode == "turns":
        for s in range(steps):
            b = [next(o) for _ in range(B)]; m = max(map(max, b))
            if t < keep: bars += [(i * 8 + j, t, t + x) for i, g in enumerate(b) for j, x in enumerate(g)]; bars.append(("train", t + m, t + m + TR))
            busy += sum(map(sum, b)); wait += m; t += m + TR
        return dict(rate=steps / t, busy=busy / (SL * t), wait=wait / t, bars=bars)
    ev = []; free = list(range(SL)); n = 0; left = {}; places = {}; ready = 0; tr_free = 0.0; tr_end = None; tr_idle = 0.0; last = 0.0
    def start(t):
        nonlocal n, busy
        while len(free) >= 8:
            g = next(o); pl = [free.pop(0) for _ in range(8)]; left[n] = 8; places[n] = pl
            for p, x in zip(pl, g):
                heapq.heappush(ev, (t + x, 0, n, p)); busy += x
                if t < keep: bars.append((p, t, t + x))
            n += 1
    start(0.0); training = False; idle_from = 0.0
    while done < steps:
        t, kind, k, p = heapq.heappop(ev)
        if kind == 0:
            left[k] -= 1
            if mode == "sample": free.append(p)
            if left[k] == 0:
                ready += 1
                if mode == "group": free.extend(places[k])
            free.sort(); start(t)
        else: training = False; done += 1; idle_from = t
        if not training and ready >= B:
            ready -= B; training = True; tr_idle += t - idle_from; heapq.heappush(ev, (t + TR, 1, 0, 0))
            if t < keep: bars.append(("train", t, t + TR))
    over = sum(e[0] - t for e in ev if e[1] == 0); return dict(rate=steps / t, busy=(busy - over) / (SL * t), wait=tr_idle / t, bars=bars, left=ready)
if __name__ == "__main__":
    O = dict(places=SL, batch=B * 8, mean_len=mean, train=TR, longest=max(map(max, G)), shortest=min(map(min, G)))
    for m in ("turns", "group", "sample"):
        a = [sim(m, s) for s in range(40)]; f = lambda k: sum(x[k] for x in a) / len(a); O[m] = dict(rate=f("rate"), busy=f("busy"), wait=f("wait"), busy_range=[min(x["busy"] for x in a), max(x["busy"] for x in a)], bars=sim(m, 0, 40, keep=7 * mean)["bars"])
    for m in ("group", "sample"): O[m]["speedup"] = O[m]["rate"] / O["turns"]["rate"]
    print({k: v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "bars"} for k, v in O.items()}); (R / "sim/queue.json").write_text(json.dumps(O))
