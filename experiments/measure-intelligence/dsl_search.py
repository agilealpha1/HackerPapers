"""Our own test: a brute-force program search over hand-written grid operations, on ARC.

Every program is a chain of up to 3 operations from OPS (plus an optional colour swap learned from the
demonstrations). For each task we try programs from short to long, keep the ones that turn every
demonstration input into its output, and answer with the test outputs of the first 3 distinct ones
(ARC allows 3 tries). A task counts as solved when one of those tries matches every test output exactly.

usage: python -I dsl_search.py <arc data dir> <out.json> [workers]
"""
import json, sys, time, pathlib
from multiprocessing import Pool
import numpy as np

A = lambda g: np.array(g, dtype=np.int8)


def bbox(g):
    ys, xs = np.nonzero(g)
    if len(ys) == 0: return None
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def objects(g):
    """4-connected groups of same-colour, non-zero cells."""
    h, w = g.shape; seen = np.zeros_like(g, bool); out = []
    for y in range(h):
        for x in range(w):
            if g[y, x] and not seen[y, x]:
                c = g[y, x]; st = [(y, x)]; seen[y, x] = True; cells = []
                while st:
                    a, b = st.pop(); cells.append((a, b))
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        p, q = a + da, b + db
                        if 0 <= p < h and 0 <= q < w and not seen[p, q] and g[p, q] == c:
                            seen[p, q] = True; st.append((p, q))
                ys = [a for a, _ in cells]; xs = [b for _, b in cells]
                out.append((len(cells), g[min(ys):max(ys) + 1, min(xs):max(xs) + 1].copy()))
    return out


def obj_pick(g, key):
    ob = objects(g)
    if not ob: return None
    return key(ob)[1]


def gravity(g):
    o = np.zeros_like(g)
    for x in range(g.shape[1]):
        col = g[:, x][g[:, x] != 0]
        if len(col): o[-len(col):, x] = col
    return o


def fill_holes(g):
    """Cells of colour 0 that cannot reach the border get colour -1 (later mapped by the colour swap)."""
    h, w = g.shape; out = g.copy(); reach = np.zeros_like(g, bool)
    st = [(y, x) for y in range(h) for x in (0, w - 1)] + [(y, x) for x in range(w) for y in (0, h - 1)]
    st = [(y, x) for y, x in st if g[y, x] == 0]
    for y, x in st: reach[y, x] = True
    while st:
        a, b = st.pop()
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p, q = a + da, b + db
            if 0 <= p < h and 0 <= q < w and not reach[p, q] and g[p, q] == 0:
                reach[p, q] = True; st.append((p, q))
    out[(g == 0) & ~reach] = 10  # a marker colour; the learned colour swap can turn it into any colour
    return out


def halves(g, axis, which):
    n = g.shape[axis]
    if n % 2: return None
    return np.split(g, 2, axis)[which]


def most_color_only(g):
    v, c = np.unique(g[g != 0], return_counts=True)
    if len(v) == 0: return None
    return np.where(g == v[c.argmax()], g, 0)


OPS = {
    "rotate 90": lambda g: np.rot90(g, -1), "rotate 180": lambda g: np.rot90(g, 2), "rotate 270": lambda g: np.rot90(g, 1),
    "flip left-right": np.fliplr, "flip up-down": np.flipud, "transpose": lambda g: g.T,
    "crop to content": bbox,
    "largest object": lambda g: obj_pick(g, lambda o: max(o, key=lambda t: t[0])),
    "smallest object": lambda g: obj_pick(g, lambda o: min(o, key=lambda t: t[0])),
    "scale x2": lambda g: np.kron(g, np.ones((2, 2), np.int8)), "scale x3": lambda g: np.kron(g, np.ones((3, 3), np.int8)),
    "tile 2x2": lambda g: np.tile(g, (2, 2)), "tile 3x3": lambda g: np.tile(g, (3, 3)),
    "mirror right": lambda g: np.hstack([g, np.fliplr(g)]), "mirror down": lambda g: np.vstack([g, np.flipud(g)]),
    "mirror 4 ways": lambda g: np.vstack([np.hstack([g, np.fliplr(g)]), np.flipud(np.hstack([g, np.fliplr(g)]))]),
    "gravity down": gravity, "fill enclosed": fill_holes, "keep main colour": most_color_only,
    "left half": lambda g: halves(g, 1, 0), "right half": lambda g: halves(g, 1, 1),
    "top half": lambda g: halves(g, 0, 0), "bottom half": lambda g: halves(g, 0, 1),
}
NAMES = list(OPS)


def learn_colormap(outs, targets):
    """One colour -> colour table that turns every grid in outs into its target, or None."""
    m = {}
    for o, t in zip(outs, targets):
        if o.shape != t.shape: return None
        for a, b in zip(o.ravel().tolist(), t.ravel().tolist()):
            if m.setdefault(a, b) != b: return None
    return m


def apply_map(g, m):
    out = g.copy()
    for a, b in m.items(): out[g == a] = b
    if (out == 10).any(): return None
    return out


def solve(task):
    tr = [(A(p["input"]), A(p["output"])) for p in task["train"]]
    te = [(A(p["input"]), A(p["output"])) for p in task["test"]]
    ins = [i for i, _ in tr] + [i for i, _ in te]; nt = len(tr)
    targets = [o for _, o in tr]
    frontier = [((), ins)]; seen = {tuple(g.tobytes() + bytes(g.shape) for g in ins)}
    fits, tried = [], 0
    for depth in range(0, 4):
        nxt = []
        for prog, gs in frontier:
            tried += 1
            if all(g.shape == t.shape and (g == t).all() for g, t in zip(gs[:nt], targets)) and not any((g == 10).any() for g in gs):
                fits.append((prog, gs[nt:]))
            else:
                m = learn_colormap(gs[:nt], targets)
                if m is not None and m != {k: k for k in m}:
                    mapped = [apply_map(g, {**m, **{k: k for k in range(10) if k not in m}}) for g in gs]
                    if all(x is not None for x in mapped):
                        fits.append((prog + ("swap colours",), mapped[nt:]))
            if depth == 3: continue
            for n in NAMES:
                try:
                    out = [OPS[n](g) for g in gs]
                except Exception:
                    continue
                if any(o is None or o.size == 0 or max(o.shape) > 30 for o in out): continue
                key = tuple(o.tobytes() + bytes(o.shape) for o in out)
                if key in seen: continue
                seen.add(key); nxt.append((prog + (n,), out))
        frontier = nxt
        if len(fits) >= 3: break
    guesses, keys = [], set()
    for prog, outs in fits:
        k = tuple(o.tobytes() + bytes(o.shape) for o in outs)
        if k in keys: continue
        keys.add(k); guesses.append((prog, outs))
        if len(guesses) == 3: break
    ok = any(all(o.shape == t.shape and (o == t).all() for o, (_, t) in zip(outs, te)) for _, outs in guesses)
    win = next((" → ".join(p) for p, outs in guesses if all(o.shape == t.shape and (o == t).all() for o, (_, t) in zip(outs, te))), None)
    return dict(solved=ok, fit_demos=len(guesses) > 0, program=win, first_fit=" → ".join(guesses[0][0]) if guesses else None, tried=tried)


def run(path):
    t = json.loads(pathlib.Path(path).read_text())
    t0 = time.time(); r = solve(t); r["sec"] = round(time.time() - t0, 3); r["id"] = pathlib.Path(path).stem
    return r


if __name__ == "__main__":
    root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    res = {}
    with Pool(W) as pool:
        for split in ("training", "evaluation"):
            files = sorted((root / split).glob("*.json")); t0 = time.time()
            rs = pool.map(run, files, chunksize=4)
            res[split] = dict(tasks=len(rs), solved=sum(r["solved"] for r in rs), fit_but_wrong=sum(r["fit_demos"] and not r["solved"] for r in rs),
                              programs_tried=sum(r["tried"] for r in rs), minutes=round((time.time() - t0) / 60, 2), results=rs)
            print(split, res[split]["solved"], "/", len(rs), "fit-but-wrong", res[split]["fit_but_wrong"], "min", res[split]["minutes"], flush=True)
    res["ops"] = NAMES
    out.write_text(json.dumps(res, indent=1))
