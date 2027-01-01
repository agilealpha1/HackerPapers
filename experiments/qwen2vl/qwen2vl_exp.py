"""Qwen2-VL episode, our own tests on one cloud GPU with Qwen2-VL-2B-Instruct. Each part prints  RES <part> <chunk> <chunks> <gz+b64 json>.
dir   : "left / right / above / below?" while the picture's position numbers are normal, swapped, mirrored, all equal, or counted 1D
box   : where the model puts a box around one shape, with the same changes
time  : "which color came first?" in a short video, with time numbers normal, reversed, all equal, or counted 1D
shape : codes on pages of different shapes: own shape against a squashed square with about as many tokens
zoom  : small print, the same picture enlarged 1x to 8x before the model sees it
ocr   : 500 OCRBench pictures: every picture at its own size against one fixed number of tokens
Every picture except OCRBench is drawn here, so the answers are known."""
import base64, gzip, json, math, os, random, re, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "transformers", "datasets", "accelerate"], check=False)
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
import transformers
assert torch.cuda.is_available(); print("GPU", torch.cuda.get_device_name(0), "transformers", transformers.__version__, flush=True)
NAME = "Qwen/Qwen2-VL-2B-Instruct"; T4 = "T4" in torch.cuda.get_device_name(0); DT = torch.float16 if T4 else torch.bfloat16
proc = AutoProcessor.from_pretrained(NAME); tok = proc.tokenizer
model = Qwen2VLForConditionalGeneration.from_pretrained(NAME, dtype=DT, device_map="cuda").eval(); IMG, VID = model.config.image_token_id, model.config.video_token_id
CAP = 4096                                                   # largest number of tokens per picture in our runs
PARTS = os.environ.get("PARTS", "dir,box,time,shape,zoom,ocr").split(",")

def out(part, d):
    b = base64.b64encode(gzip.compress(json.dumps(d).encode())).decode(); c = [b[i:i + 3000] for i in range(0, len(b), 3000)]
    for i, x in enumerate(c): print("RES", part, i, len(c), x, flush=True)

# ---- change the position numbers of picture tokens
MODE, HITS = "normal", [0]
owner = model.model if hasattr(model.model, "get_rope_index") else model; orig = owner.get_rope_index
def patched(*a, **k):
    pos, delta = orig(*a, **k); ids = k.get("input_ids", a[0] if a else None); HITS[0] += 1
    if MODE == "normal" or ids is None: return pos, delta
    pos = pos.clone(); assert ids.shape[0] == 1
    if MODE == "1d": n = ids.shape[1]; pos[:] = torch.arange(n, device=pos.device); return pos, torch.zeros_like(delta)
    m = (ids[0] == IMG) | (ids[0] == VID); p = pos[:, 0, m]; s = p.min()
    if MODE == "swap": p = p[[0, 2, 1]]
    elif MODE == "mirror": p[2] = p[2].max() + p[2].min() - p[2]
    elif MODE == "flat": p[1:] = s
    elif MODE == "trev": p[0] = p[0].max() + p[0].min() - p[0]
    elif MODE == "tflat": p[0] = s
    pos[:, 0, m] = p; return pos, delta
owner.get_rope_index = patched

def sized(im, n=None, square=False, lo=4, hi=CAP):
    """resize to a multiple of 28 px. n: about n tokens; otherwise its own size, kept between lo and hi tokens"""
    w, h = im.size
    if square: s = max(1, round(math.sqrt(n))) * 28; return im.resize((s, s), Image.BICUBIC)
    a = w * h / 784; t = n if n else min(max(a, lo), hi); f = math.sqrt(t / a); W, H = max(1, round(w * f / 28)), max(1, round(h * f / 28))
    return im.resize((W * 28, H * 28), Image.BICUBIC)
ntok = lambda im: im.size[0] * im.size[1] // 784

def inputs(q, im=None, vid=None, pre=""):
    c = [{"type": "image"}] if im is not None else [{"type": "video"}]
    t = proc.apply_chat_template([{"role": "user", "content": c + [{"type": "text", "text": q}]}], tokenize=False, add_generation_prompt=True) + pre
    if im is not None: x = proc(text=[t], images=[im], return_tensors="pt", min_pixels=784, max_pixels=784 * 20000)
    else: x = proc(text=[t], videos=[vid], return_tensors="pt", do_sample_frames=False, min_pixels=784, max_pixels=784 * 20000)
    if im is not None: assert int((x["input_ids"] == IMG).sum()) == ntok(im), (im.size, int((x["input_ids"] == IMG).sum()))
    return x.to("cuda")
@torch.no_grad()
def gen(x, n=24, special=False):
    o = model.generate(**x, max_new_tokens=n, do_sample=False); return tok.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=not special).strip()
@torch.no_grad()
def choose(x, words):
    lo = model(**x).logits[0, -1].float(); ids = [tok.encode(w)[0] for w in words]; assert len(set(ids)) == len(ids); return words[int(lo[ids].argmax())]

fp = [p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf") if os.path.exists(p)]
if not fp:
    import matplotlib; fp = [os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/DejaVuSans.ttf")]
F = lambda s: ImageFont.truetype(fp[0], s)
COL = {"red": "#D62728", "blue": "#1F77B4", "green": "#2CA02C", "orange": "#FF7F0E", "black": "#111111"}; SH = ["circle", "square", "triangle", "star"]; AB = "ACDEFHJKLMNPRTUVWXY34679"
def draw(d, k, x, y, r, c):
    if k == "circle": d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    elif k == "square": d.rectangle([x - r, y - r, x + r, y + r], fill=c)
    elif k == "triangle": d.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=c)
    else: d.polygon([(x + (r if i % 2 == 0 else r * .42) * math.sin(math.pi * i / 5), y - (r if i % 2 == 0 else r * .42) * math.cos(math.pi * i / 5)) for i in range(10)], fill=c)
MODES = ["normal", "swap", "mirror", "flat", "1d"]

def t_dir():
    global MODE
    rnd = random.Random(7); S, W = 448, ["left", "right", "above", "below"]; R = []
    for i in range(200):
        a = W[i % 4]; (c1, k1), (c2, k2) = rnd.sample([(c, k) for c in COL for k in SH], 2)
        m, u = rnd.randint(110, 338), sorted([rnd.randint(60, 190), rnd.randint(258, 388)]); f = a in ("left", "above"); p, q = (u[0], u[1]) if f else (u[1], u[0])
        A, B = ((p, m), (q, m)) if a in ("left", "right") else ((m, p), (m, q)); im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im); draw(d, k1, *A, 34, COL[c1]); draw(d, k2, *B, 34, COL[c2])
        x = inputs(f"Where is the {c1} {k1} relative to the {c2} {k2}? Answer with one word: left, right, above or below.", im); r = {"a": a, "one": [c1, k1, *A], "two": [c2, k2, *B]}
        for MODE in MODES: r[MODE] = choose(x, W)
        R.append(r)
    MODE = "normal"; assert HITS[0] >= 200 * len(MODES), HITS
    for m in MODES: print("dir", m, sum(r[m] == r["a"] for r in R), "of", len(R), {a: [sum(r[m] == b for r in R if r["a"] == a) for b in W] for a in W}, flush=True)
    out("dir", {"rows": R, "words": W})

def t_box():
    global MODE
    rnd = random.Random(8); S = 560; R = []
    for i in range(100):
        c, k = rnd.choice(["red", "blue", "green", "orange"]), rnd.choice(SH); x0, y0, r0 = rnd.randint(50, 510), rnd.randint(50, 510), 36; im = Image.new("RGB", (S, S), "white"); draw(ImageDraw.Draw(im), k, x0, y0, r0, COL[c])
        x = inputs(f"Find the {c} {k} and give its bounding box.", im, pre=f"<|object_ref_start|>the {c} {k}<|object_ref_end|><|box_start|>("); r = {"c": c, "k": k, "xy": [x0 / S, y0 / S]}
        for MODE in MODES:
            g = gen(x, 20); v = [int(q) for q in re.findall(r"\d+", g)[:4]]; r[MODE] = [(v[0] + v[2]) / 2000, (v[1] + v[3]) / 2000] if len(v) == 4 else None
        R.append(r)
    MODE = "normal"
    for m in MODES:
        ok = [r for r in R if r[m]]; e = [math.dist(r[m], r["xy"]) for r in ok]; ex = [math.dist(r[m], [1 - r["xy"][0], r["xy"][1]]) for r in ok]; es = [math.dist(r[m], r["xy"][::-1]) for r in ok]
        print("box", m, "parsed", len(ok), "median distance: true %.3f mirrored %.3f swapped %.3f" % tuple(float(np.median(z)) for z in (e, ex, es)), flush=True)
    out("box", R)

def t_time():
    global MODE
    rnd = random.Random(9); M = ["normal", "trev", "tflat", "1d"]; R = []
    for i in range(120):
        cs = rnd.sample(list(COL), 4); n = 8; order = cs; fr = []
        for s in range(n):                                    # 8 time steps of 2 equal frames; each color is on screen for 2 steps
            im = Image.new("RGB", (252, 252), "white"); draw(ImageDraw.Draw(im), "circle", 126, 126, 70, COL[order[s // 2]]); fr += [np.asarray(im)] * 2
        i1, i2 = sorted(rnd.sample(range(4), 2)); a, b = order[i1], order[i2]; o = [a, b] if i % 2 else [b, a]
        x = inputs(f"Which circle appears first in the video, the {o[0]} one or the {o[1]} one? Answer with one word.", vid=np.stack(fr)); r = {"order": order, "ask": o, "a": a, "gap": i2 - i1}
        for MODE in M: r[MODE] = choose(x, o)
        if i == 0: MODE = "normal"; print("time example", gen(x, 12), "tokens", int((x["input_ids"] == VID).sum()), "grid", x["video_grid_thw"].tolist(), flush=True)
        R.append(r)
    MODE = "normal"
    for m in M: print("time", m, sum(r[m] == r["a"] for r in R), "of", len(R), {g: [sum(r[m] == r["a"] for r in R if r["gap"] == g), sum(r["gap"] == g for r in R)] for g in (1, 2, 3)}, flush=True)
    out("time", R)

def page(rnd, w, h, fs, rows):
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im); f = F(fs); names = rnd.sample(["Pump", "Valve", "Motor", "Filter", "Sensor", "Cable", "Fan", "Relay", "Switch", "Boiler", "Heater", "Gauge"], rows); cd = ["".join(rnd.choice(AB) for _ in range(6)) for _ in names]
    return im, d, f, names, cd
norm = lambda s: re.sub(r"[^A-Z0-9]", "", s.upper())
def t_shape():
    rnd = random.Random(10); R = []
    for asp in (1, 2, 4, 8):                                  # same area, about 800 tokens, 8 lines of 18 px print
        w = round(math.sqrt(630000 / asp) / 28) * 28; h = round(630000 / w / 28) * 28
        for i in range(40):
            im, d, f, names, cd = page(rnd, w, h, 18, 8)
            for j, (n, c) in enumerate(zip(names, cd)): d.text((16, 30 + j * (h - 80) / 8), f"{n}: {c}", fill="#222", font=f)
            k = rnd.randrange(8); q = f"What is the code next to {names[k]}? Answer with the code only."; r = {"asp": asp, "size": [w, h], "a": cd[k]}
            for key, v in (("own", sized(im)), ("same256", sized(im, 256)), ("sq256", sized(im, 256, True)), ("sq784", sized(im, 784, True)), ("sq64", sized(im, 64, True))): g = gen(inputs(q, v), 14); r[key] = [int(cd[k] in norm(g)), ntok(v), g[:24]]
            R.append(r)
        S = [r for r in R if r["asp"] == asp]; print("shape 1:%d" % asp, {k: (sum(r[k][0] for r in S), S[0][k][1]) for k in ("own", "same256", "sq256", "sq784", "sq64")}, "of", len(S), flush=True)
    out("shape", R)

def t_zoom():
    rnd = random.Random(11); R = []; Z = (1, 1.5, 2, 3, 4, 6, 8)
    for fs in (8, 10, 14):
        for i in range(40):
            im, d, f, names, cd = page(rnd, 224, 224, fs, 6)
            for j, (n, c) in enumerate(zip(names, cd)): d.text((12 + rnd.randint(0, 20), 14 + j * 34), f"{n}: {c}", fill="#222", font=f)
            k = rnd.randrange(6); q = f"What is the code next to {names[k]}? Answer with the code only."; r = {"fs": fs, "a": cd[k]}
            for z in Z: v = im.resize((round(8 * z) * 28,) * 2, Image.BICUBIC); g = gen(inputs(q, v), 14); r[str(z)] = [int(cd[k] in norm(g)), ntok(v), g[:24]]
            R.append(r)
        S = [r for r in R if r["fs"] == fs]; print("zoom", fs, "px", {z: (sum(r[str(z)][0] for r in S), S[0][str(z)][1]) for z in Z}, "of", len(S), flush=True)
    out("zoom", R)

def t_ocr():
    from datasets import load_dataset
    ds = load_dataset("echo840/OCRBench", split="test"); R = []; t0 = time.time(); print("ocr", len(ds), ds.column_names, flush=True)
    for i in range(0, len(ds), 2):
        e = ds[i]; im = e["image"].convert("RGB"); A = e["answer"] if isinstance(e["answer"], list) else [e["answer"]]; hme = "Handwritten Mathematical" in str(e.get("question_type", "")); r = {"i": i, "type": e.get("question_type"), "size": list(im.size)}
        cl = lambda s: s.strip().replace("\n", " ").replace(" ", "") if hme else s.lower().strip().replace("\n", " ")
        V = [("own", sized(im)), ("own100", sized(im, lo=100))] + [(f"n{n}", sized(im, n)) for n in (64, 256, 576, 1600)] + [("sq64", sized(im, 64, True)), ("sq576", sized(im, 576, True))]
        for k, v in V: g = gen(inputs(e["question"], v), 100 if hme or "Key Information" in str(e.get("question_type")) else 40); r[k] = [int(any(cl(str(a)) in cl(g) for a in A)), ntok(v)]
        R.append(r)
        if i % 100 == 0: print("ocr", i, round(time.time() - t0), "s", {k: (round(100 * float(np.mean([x[k][0] for x in R])), 1), round(float(np.mean([x[k][1] for x in R])))) for k, _ in V}, flush=True)
    print("ocr all", len(R), {k: (round(100 * float(np.mean([x[k][0] for x in R])), 1), round(float(np.mean([x[k][1] for x in R])))) for k, _ in V}, flush=True); out("ocr", R)

for p in PARTS: t = time.time(); globals()["t_" + p](); print("PART", p, round(time.time() - t), "s", flush=True)
print("ALL_DONE", flush=True)
