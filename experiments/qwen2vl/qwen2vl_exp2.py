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

# ==== second set: controls. The vision part has its own row and column numbers (2D-RoPE); change those too
VM, VH, GRID = "normal", [0], [None]
def vhook(mod, args, kw):
    if VM == "normal": return None
    _, H, W = GRID[0]; h, w = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    o = lambda z: z.reshape(H // 2, 2, W // 2, 2).permute(0, 2, 1, 3).flatten()
    h, w = o(h), o(w); at = torch.empty(H, W, dtype=torch.long); at[h, w] = torch.arange(H * W)
    ix = {"vmirror": at[h, W - 1 - w], "vflat": torch.zeros(H * W, dtype=torch.long), "vswap": at[w, h] if H == W else None}[VM]
    f = lambda pe: tuple(z[ix.to(z.device)] for z in pe); VH[0] += 1
    if kw.get("position_embeddings") is not None: assert kw["position_embeddings"][0].shape[0] == H * W; kw = dict(kw); kw["position_embeddings"] = f(kw["position_embeddings"]); return args, kw
    j = [i for i, z in enumerate(args) if isinstance(z, tuple) and len(z) == 2]; assert len(j) == 1; args = list(args); args[j[0]] = f(args[j[0]]); return tuple(args), kw
vis = model.model.visual if hasattr(model.model, "visual") else model.visual
for b in vis.blocks: b.register_forward_pre_hook(vhook, with_kwargs=True)
C2 = {"normal": ("normal", "normal"), "lm_mirror": ("mirror", "normal"), "lm_flat": ("flat", "normal"), "vis_mirror": ("normal", "vmirror"), "vis_flat": ("normal", "vflat"), "vis_swap": ("normal", "vswap"), "both_mirror": ("mirror", "vmirror"), "both_flat": ("flat", "vflat")}
def setm(k):
    global MODE, VM
    MODE, VM = C2[k] if k in C2 else (k, "normal")

@torch.no_grad()
def t_check():
    """do the changes really reach the model?"""
    im = Image.new("RGB", (448, 448), "white"); draw(ImageDraw.Draw(im), "circle", 100, 224, 40, COL["red"]); draw(ImageDraw.Draw(im), "square", 350, 224, 40, COL["blue"]); x = inputs("Where is the red circle relative to the blue square? Answer with one word: left, right, above or below.", im); GRID[0] = x["image_grid_thw"][0].tolist(); base = None; R = {}
    for k in ["normal", "swap", "mirror", "flat", "1d", "vis_mirror", "vis_flat", "vis_swap", "both_mirror", "both_flat"]:
        setm(k); h0, v0 = HITS[0], VH[0]; lo = model(**x).logits[0, -1].float(); base = lo if base is None else base; kl = float((base.softmax(-1) * (base.log_softmax(-1) - lo.log_softmax(-1))).sum())
        kw = dict(image_grid_thw=x["image_grid_thw"], attention_mask=x["attention_mask"])
        if "mm_token_type_ids" in x: kw["mm_token_type_ids"] = x["mm_token_type_ids"]
        pos = owner.get_rope_index(input_ids=x["input_ids"], **kw)[0][:, 0]; m = x["input_ids"][0] == IMG; pp = pos[:, m]
        R[k] = {"first3": pp[:, :3].tolist(), "last": pp[:, -1].tolist(), "kl": kl, "hits": HITS[0] - h0, "vhits": VH[0] - v0}; print("check", k, R[k], flush=True)
    setm("normal"); out("check", R)

def t_dir2():
    rnd = random.Random(7); S, W = 448, ["left", "right", "above", "below"]; R = []
    for i in range(200):
        a = W[i % 4]; (c1, k1), (c2, k2) = rnd.sample([(c, k) for c in COL for k in SH], 2)
        m, u = rnd.randint(110, 338), sorted([rnd.randint(60, 190), rnd.randint(258, 388)]); f = a in ("left", "above"); p, q = (u[0], u[1]) if f else (u[1], u[0])
        A, B = ((p, m), (q, m)) if a in ("left", "right") else ((m, p), (m, q)); im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im); draw(d, k1, *A, 34, COL[c1]); draw(d, k2, *B, 34, COL[c2])
        x = inputs(f"Where is the {c1} {k1} relative to the {c2} {k2}? Answer with one word: left, right, above or below.", im); GRID[0] = x["image_grid_thw"][0].tolist(); r = {"a": a}
        for k in C2: setm(k); r[k] = choose(x, W)
        R.append(r)
    setm("normal")
    for k in C2: print("dir2", k, sum(r[k] == r["a"] for r in R), "of", len(R), {a: [sum(r[k] == b for r in R if r["a"] == a) for b in W] for a in W}, flush=True)
    out("dir2", R)

def t_box2():
    rnd = random.Random(8); S = 560; R = []
    for i in range(60):
        c, k0 = rnd.choice(["red", "blue", "green", "orange"]), rnd.choice(SH); x0, y0 = rnd.randint(50, 510), rnd.randint(50, 510); im = Image.new("RGB", (S, S), "white"); draw(ImageDraw.Draw(im), k0, x0, y0, 36, COL[c])
        x = inputs(f"Find the {c} {k0} and give its bounding box.", im, pre=f"<|object_ref_start|>the {c} {k0}<|object_ref_end|><|box_start|>("); GRID[0] = x["image_grid_thw"][0].tolist(); r = {"xy": [x0 / S, y0 / S]}
        for k in C2: setm(k); v = [int(q) for q in re.findall(r"\d+", gen(x, 20))[:4]]; r[k] = [(v[0] + v[2]) / 2000, (v[1] + v[3]) / 2000] if len(v) == 4 else None
        R.append(r)
    setm("normal")
    for k in C2:
        ok = [r for r in R if r[k]]; X, Y = np.array([r["xy"] for r in ok]), np.array([r[k] for r in ok]); e = lambda t: round(100 * float(np.mean(np.linalg.norm(Y - t, axis=1) < .08)))
        print("box2", k, "parsed", len(ok), "near true / mirrored / swapped place %:", e(X), e(np.c_[1 - X[:, 0], X[:, 1]]), e(X[:, ::-1]), "corr x %.2f y %.2f" % (np.corrcoef(X[:, 0], Y[:, 0])[0, 1], np.corrcoef(X[:, 1], Y[:, 1])[0, 1]), flush=True)
    out("box2", R)

def t_grid():
    rnd = random.Random(12); S, n = 560, 5; R = []; K = ["normal", "swap", "mirror", "flat", "1d", "vis_mirror", "vis_flat", "both_flat"]
    for i in range(120):
        L = rnd.sample("ABCDEFGHJKLMNPRSTUVWXYZ2345", 25); im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im); s = S // n
        for a in range(n + 1): d.line([0, a * s, S, a * s], fill="#999", width=2); d.line([a * s, 0, a * s, S], fill="#999", width=2)
        for j, l in enumerate(L): d.text((j % n * s + s / 2, j // n * s + s / 2), l, fill="#111", font=F(48), anchor="mm")
        y, z = rnd.randrange(n), rnd.randrange(n); x = inputs(f"The picture shows a table with {n} rows and {n} columns. Which character is in row {y + 1}, column {z + 1}? Answer with the character only.", im); GRID[0] = x["image_grid_thw"][0].tolist(); r = {"row": y, "col": z, "L": "".join(L)}
        for k in K: setm(k); g = gen(x, 4).upper(); r[k] = g[:1]
        R.append(r)
    setm("normal")
    for k in K: g = lambda f: sum(r[k] == r["L"][f(r["row"], r["col"])] for r in R); print("grid", k, "right", g(lambda a, b: a * 5 + b), "mirrored", g(lambda a, b: a * 5 + 4 - b), "swapped", g(lambda a, b: b * 5 + a), "of", len(R), flush=True)
    out("grid", R)

def t_time2():
    rnd = random.Random(19); M = ["normal", "trev", "tflat", "1d"]; R = []
    for i in range(400):
        order = rnd.sample(list(COL), 4); fr = []
        for s in range(8): im = Image.new("RGB", (252, 252), "white"); draw(ImageDraw.Draw(im), "circle", 126, 126, 70, COL[order[s // 2]]); fr += [np.asarray(im)] * 2
        i1, i2 = [(0, 3), (0, 2), (1, 3), (0, 1), (1, 2), (2, 3)][i % 6]; a, b = order[i1], order[i2]; o = [a, b] if (i // 6) % 2 else [b, a]; w = "first" if (i // 12) % 2 else "last"; ans = a if w == "first" else b
        x = inputs(f"Which circle appears {w} in the video, the {o[0]} one or the {o[1]} one? Answer with one word.", vid=np.stack(fr)); r = {"order": order, "ask": o, "w": w, "a": ans, "pair": [i1, i2]}
        for k in M: setm(k); r[k] = choose(x, o)
        R.append(r)
    setm("normal")
    for k in M: print("time2", k, sum(r[k] == r["a"] for r in R), "of", len(R), {w: (sum(r[k] == r["a"] for r in R if r["w"] == w), sum(r["w"] == w for r in R)) for w in ("first", "last")}, "gap3", sum(r[k] == r["a"] for r in R if r["pair"] == [0, 3]), sum(r["pair"] == [0, 3] for r in R), flush=True)
    out("time2", R)

for p in ["check", "dir2", "box2", "grid", "time2"]: t = time.time(); globals()["t_" + p](); print("PART", p, round(time.time() - t), "s", flush=True)
print("ALL_DONE", flush=True)
