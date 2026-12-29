"""Generate our own vision tests: every image is drawn by this script, so every answer is known. seed fixed.
read (code at 5 text heights), count, locate (box), chart (bar value), grid (row/column lookup), needle (one odd frame in 8..128 frames)."""
import json, math, pathlib, random
from PIL import Image, ImageDraw, ImageFont
import os
R = pathlib.Path(os.environ["QVL_ROOT"]) if "QVL_ROOT" in os.environ else pathlib.Path(__file__).resolve().parent.parent; O = R / "sim/tests"; O.mkdir(parents=True, exist_ok=True); rnd = random.Random(20261229); T = []
FD = pathlib.Path(os.environ.get("QVL_FONTS", r"C:\Windows\Fonts")); N0, N1 = ("arial.ttf", "arialbd.ttf") if os.name == "nt" else ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
F = lambda s, b=False: ImageFont.truetype(str(FD / (N1 if b else N0)), s)
COL = {"red": "#D62728", "blue": "#1F77B4", "green": "#2CA02C", "orange": "#FF7F0E", "yellow": "#E8C500", "black": "#111111"}; SH = ["circle", "square", "triangle", "star"]
AB = "ACDEFHJKLMNPRTUVWXY34679"
def shape(d, k, x, y, r, c):
    if k == "circle": d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    elif k == "square": d.rectangle([x - r, y - r, x + r, y + r], fill=c)
    elif k == "triangle": d.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=c)
    else: d.polygon([(x + (r if i % 2 == 0 else r * .42) * math.sin(math.pi * i / 5), y - (r if i % 2 == 0 else r * .42) * math.cos(math.pi * i / 5)) for i in range(10)], fill=c)
def add(task, lv, i, im, q, a, **k): n = f"{task}_{lv}_{i:02d}.png"; im.save(O / n); T.append(dict(id=n[:-4], task=task, level=lv, imgs=[n], q=q, a=a, **k))
W = 768
for h in (8, 10, 12, 16, 24):                               # cap height is about 0.72 of the font size
    for i in range(16):
        im = Image.new("RGB", (W, W), "white"); d = ImageDraw.Draw(im); f = F(h); names = rnd.sample(["Pump", "Valve", "Motor", "Filter", "Sensor", "Cable", "Fan", "Relay", "Switch", "Boiler", "Heater", "Gauge"], 10); codes = ["".join(rnd.choice(AB) for _ in range(6)) for _ in names]
        for j, (n, c) in enumerate(zip(names, codes)): y = 40 + j * 70; x = rnd.randint(40, 300); d.text((x, y), n, fill="#222", font=f); d.text((x + h * 6 + 20, y), c, fill="#222", font=f)
        k = rnd.randrange(10); add("read", h, i, im, f"What is the code next to {names[k]}? Answer with the code only.", codes[k], text="\n".join(f"{n}: {c}" for n, c in zip(names, codes)))
def scatter(n, r0, r1, used):
    P = []
    while len(P) < n:
        r = rnd.randint(r0, r1); x, y = rnd.randint(r + 12, W - r - 12), rnd.randint(r + 12, W - r - 12)
        if all(math.hypot(x - a, y - b) > r + c + 10 for a, b, c in P + used): P.append((x, y, r))
    return P
for lo, hi in ((2, 5), (6, 10), (11, 16), (17, 24)):
    for i in range(16):
        n = rnd.randint(lo, hi); im = Image.new("RGB", (W, W), "white"); d = ImageDraw.Draw(im); c, k = rnd.choice(["red", "blue", "green", "orange"]), rnd.choice(SH); P = scatter(n + rnd.randint(6, 12), 18, 30, [])
        for j, (x, y, r) in enumerate(P):
            if j < n: shape(d, k, x, y, r, COL[c])
            else:
                while True:
                    c2, k2 = rnd.choice(list(COL)), rnd.choice(SH)
                    if (c2, k2) != (c, k): break
                shape(d, k2, x, y, r, COL[c2])
        add("count", f"{lo}-{hi}", i, im, f"How many {c} {k}s are there? Answer with a number only.", n)
for r in (10, 18, 30, 50):
    for i in range(16):
        im = Image.new("RGB", (W, W), "white"); d = ImageDraw.Draw(im); c, k = rnd.choice(["red", "blue", "green", "orange"]), rnd.choice(SH); P = scatter(16, r, r, [])
        for j, (x, y, q) in enumerate(P):
            if j == 0: shape(d, k, x, y, q, COL[c]); box = [x - q, y - q, x + q, y + q]
            else:
                while True:
                    c2, k2 = rnd.choice(list(COL)), rnd.choice(SH)
                    if (c2, k2) != (c, k): break
                shape(d, k2, x, y, q, COL[c2])
        add("locate", r * 2, i, im, f'Locate the {c} {k}. Output its bounding box in JSON: {{"bbox_2d": [x1, y1, x2, y2]}}', [v * 1000 / W for v in box])
for nb in (4, 8, 12, 16):
    for i in range(16):
        im = Image.new("RGB", (W, W), "white"); d = ImageDraw.Draw(im); v = [rnd.randint(8, 98) for _ in range(nb)]; L = [chr(65 + j) for j in range(nb)]; x0, y0, H = 80, 690, 600; w = (W - 110) / nb
        for t in range(0, 101, 20): y = y0 - H * t / 100; d.line([x0, y, W - 20, y], fill="#CCC"); d.text((36, y - 10), str(t), fill="#222", font=F(20))
        for j in range(nb): x = x0 + 8 + j * w; d.rectangle([x, y0 - H * v[j] / 100, x + w * .7, y0], fill=COL["blue"]); d.text((x + w * .35 - 7, y0 + 10), L[j], fill="#222", font=F(20))
        k = rnd.randrange(nb); add("chart", nb, i, im, f"What is the value of bar {L[k]}? Answer with a number only.", v[k], text="\n".join(f"bar {a}: {b}" for a, b in zip(L, v)))
for n in (4, 6, 8, 10):
    for i in range(16):
        im = Image.new("RGB", (W, W), "white"); d = ImageDraw.Draw(im); s = W / n; G = [[(rnd.choice(list(COL)), rnd.choice(SH)) for _ in range(n)] for _ in range(n)]
        for a in range(n + 1): d.line([0, a * s, W, a * s], fill="#999", width=2); d.line([a * s, 0, a * s, W], fill="#999", width=2)
        for a in range(n):
            for b in range(n): shape(d, G[a][b][1], (b + .5) * s, (a + .5) * s, s * .3, COL[G[a][b][0]])
        a, b = rnd.randrange(n), rnd.randrange(n); add("grid", n, i, im, f"This is a grid. Count rows from the top and columns from the left, starting at 1. What is in row {a + 1}, column {b + 1}? Answer with color and shape only (shapes: circle, square, triangle, star).", list(G[a][b]), text="\n".join(f"row {r + 1}: " + ", ".join(f"column {c + 1} {G[r][c][0]} {G[r][c][1]}" for c in range(n)) for r in range(n)))
S = 224
def frame(txt=None):
    im = Image.new("RGB", (S, S), "#%02X%02X%02X" % tuple(rnd.randint(150, 225) for _ in range(3))); d = ImageDraw.Draw(im)
    for _ in range(4): shape(d, rnd.choice(SH), rnd.randint(30, S - 30), rnd.randint(30, S - 30), rnd.randint(12, 26), rnd.choice(["#777", "#99A", "#A98", "#8A9"]))
    if txt: d.rectangle([52, 82, 172, 142], fill="#D62728"); d.text((112, 112), txt, fill="white", font=F(40, True), anchor="mm")
    return im
for n in (16, 64, 256):
    for i in range(8):
        k, code = rnd.randrange(n), str(rnd.randint(100, 999)); L = []
        for j in range(n): nm = f"needle_{n}_{i:02d}_{j:03d}.png"; frame(code if j == k else None).save(O / nm); L.append(nm)
        T.append(dict(id=f"needle_{n}_{i:02d}", task="needle", level=n, imgs=L, q='These are video frames in order, one per second. The first frame is second 0. One frame shows a red sign with a number. At what time does it appear and what is the number? Answer as JSON: {"seconds": s, "number": n}', a=[k, int(code)]))
(R / "sim/tests.json").write_text(json.dumps(T)); print(len(T), "questions", {t: sum(x["task"] == t for x in T) for t in dict.fromkeys(x["task"] for x in T)})
