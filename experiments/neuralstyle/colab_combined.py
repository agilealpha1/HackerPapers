import subprocess as _sp; _sp.call("pip install -q -U qwen-tts soundfile huggingface_hub", shell=True)
# Our own test (not from the paper): Gatys, Ecker, Bethge 2015 "A Neural Algorithm of Artistic Style", Methods eqs. (1)-(7),
# on VGG-19 (torchvision ImageNet weights, conv layers only, max pooling replaced by average pooling as in the paper, p. 9).
#   E1 content reconstructions from white noise, conv1_1..conv5_1 (Fig 1 top): pixel RMSE vs the photo per layer
#   E2 style reconstructions from white noise, layer sets {1}, {1,2}, ..., {1..5} (Fig 1 bottom)
#   E3 content (conv4_2) + style (conv1_1..conv5_1, w_l = 1/5), alpha/beta = 1e-1 ... 1e-5 (Fig 3 columns): final losses
#   E4 the same mix with max pooling instead of average pooling
#   E5 separation check: the photo vs the photo with its four quadrants swapped: content distance vs style distance
#   E6 four paintings at alpha/beta = 1e-3 (Fig 2 analogue, public-domain paintings only)
# The paper gives no optimiser, step count or image size: we use L-BFGS, 1000 iterations, 384 px wide (our choice).
# Feature scale: the paper used caffe VGG on 0-255 pixels; torchvision VGG takes std-normalised input, so its
# responses are ~57x smaller (255 * 0.224). We multiply responses by SCALE so alpha/beta means what it means in the paper.
SCALE = 255 * 0.224
ITERS = 1000
import os, json, time, io, pathlib, urllib.request
import torch, torch.nn.functional as F, torchvision
from PIL import Image
from huggingface_hub import HfApi
dev = "cuda"; torch.manual_seed(0)
print("gpu", torch.cuda.get_device_name(0), flush=True)
UA = {"User-Agent": "hackerpapers-colab/1.0 (educational video experiment)"}
SRC = {  # Wikimedia Commons; the photo is CC BY 3.0 (Andreas Praefcke), the paintings are public domain
    "photo": "https://commons.wikimedia.org/wiki/Special:FilePath/Tuebingen_Neckarfront.jpg?width=1024",
    "vangogh": "https://commons.wikimedia.org/wiki/Special:FilePath/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg?width=1024",
    "munch": "https://commons.wikimedia.org/wiki/Special:FilePath/The_Scream.jpg?width=1024",
    "turner": "https://commons.wikimedia.org/wiki/Special:FilePath/Joseph_Mallord_William_Turner_-_The_Shipwreck_of_the_Minotaur.jpg?width=1024",
    "kandinsky": "https://commons.wikimedia.org/wiki/Special:FilePath/Vassily_Kandinsky,_1913_-_Composition_7.jpg?width=1024",
}
W_ = 384
out = pathlib.Path("out"); out.mkdir(exist_ok=True)
def load(name):
    try:
        b = urllib.request.urlopen(urllib.request.Request(SRC[name], headers=UA), timeout=60).read()
        im = Image.open(io.BytesIO(b)).convert("RGB")
    except Exception as e:
        print("could not load", name, e, flush=True); return None
    h = round(im.height * W_ / im.width / 8) * 8; im = im.resize((W_, h), Image.LANCZOS); im.save(out / f"src_{name}.png")
    return torchvision.transforms.functional.to_tensor(im)[None].to(dev)
imgs = {k: load(k) for k in SRC}; assert imgs["photo"] is not None and imgs["vangogh"] is not None
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
vgg = torchvision.models.vgg19(weights="IMAGENET1K_V1").features.to(dev).eval()
for p in vgg.parameters(): p.requires_grad_(False)
NAMES = []; b, c = 1, 0
for m in vgg:
    if isinstance(m, torch.nn.Conv2d): c += 1; NAMES.append(f"conv{b}_{c}")
    elif isinstance(m, torch.nn.ReLU): NAMES.append(f"relu{b}_{c}")
    else: NAMES.append(f"pool{b}"); b += 1; c = 0
def feats(x, want, pool="avg"):
    h = (x - MEAN) / STD; o = {}
    for n, m in zip(NAMES, vgg):
        if isinstance(m, torch.nn.MaxPool2d) and pool == "avg": h = F.avg_pool2d(h, 2, 2)
        else: h = m(h)
        if n.startswith("relu") and "conv" + n[4:] in want: o["conv" + n[4:]] = h * SCALE   # responses after the ReLU, caffe scale
        if len(o) == len(want): break
    return o
def gram(Fm):  # eq. (3): F is N_l x M_l
    N = Fm.shape[1]; Fm = Fm.reshape(N, -1); return Fm @ Fm.T, N, Fm.shape[1]
def L_content(Fx, Pp): return 0.5 * ((Fx - Pp) ** 2).sum()                     # eq. (1)
def E_style(Fx, A):                                                           # eq. (4)
    G, N, M = gram(Fx); return ((G - A) ** 2).sum() / (4 * N ** 2 * M ** 2)
STY = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]
def synth(content=None, c_layer="conv4_2", style=None, s_layers=(), ab=1e-3, pool="avg", iters=ITERS, seed=0, init=None, snaps=()):
    g = torch.Generator(device=dev).manual_seed(seed)
    ref = content if content is not None else style
    x = (torch.rand(ref.shape, generator=g, device=dev) if init is None else init.clone()).requires_grad_(True)  # white noise
    want = ([c_layer] if content is not None else []) + list(s_layers)
    P = {k: v.detach() for k, v in feats(content, [c_layer], pool).items()} if content is not None else {}
    A = {k: gram(v)[0].detach() for k, v in feats(style, list(s_layers), pool).items()} if style is not None else {}
    alpha, beta = (ab, 1.0) if (content is not None and style is not None) else (1.0, 1.0)
    opt = torch.optim.LBFGS([x], max_iter=iters, history_size=50, line_search_fn="strong_wolfe")
    st = {"n": 0}; hist = []; shots = {}
    def closure():
        opt.zero_grad(); f = feats(x, want, pool)
        lc = L_content(f[c_layer], P[c_layer]) if content is not None else torch.zeros((), device=dev)
        ls = sum(E_style(f[l], A[l]) / len(s_layers) for l in s_layers) if style is not None else torch.zeros((), device=dev)   # w_l = 1/#layers
        loss = alpha * lc + beta * ls; loss.backward(); st["n"] += 1
        if st["n"] % 10 == 0: hist.append([st["n"], float(lc), float(ls)])
        if st["n"] in snaps: shots[st["n"]] = x.detach().clamp(0, 1).clone()
        return loss
    t0 = time.time(); opt.step(closure); torch.cuda.synchronize()
    with torch.no_grad():
        f = feats(x, want, pool)
        lc = float(L_content(f[c_layer], P[c_layer])) if content is not None else None
        ls = float(sum(E_style(f[l], A[l]) / len(s_layers) for l in s_layers)) if style is not None else None
    return x.detach().clamp(0, 1), dict(content_loss=lc, style_loss=ls, evals=st["n"], secs=round(time.time() - t0, 1), hist=hist), shots
def save(t, name): torchvision.transforms.functional.to_pil_image(t[0].cpu()).save(out / f"{name}.png")
res = dict(width=W_, gpu=torch.cuda.get_device_name(0), sources=SRC, loaded=[k for k, v in imgs.items() if v is not None], iters=ITERS, feature_scale=SCALE, optimiser="L-BFGS (our choice)")
photo, vg = imgs["photo"], imgs["vangogh"]
# E1 content reconstructions
res["E1"] = {}
for l in STY:
    x, r, _ = synth(content=photo, c_layer=l); save(x, f"E1_{l}"); r["pixel_rmse"] = float(((x - photo) ** 2).mean().sqrt()); r.pop("hist"); res["E1"][l] = r
    print("E1", l, r, flush=True)
# E2 style reconstructions (Starry Night)
res["E2"] = {}
for k in range(1, 6):
    x, r, _ = synth(style=vg, s_layers=STY[:k]); save(x, f"E2_{k}"); r.pop("hist"); res["E2"][str(k)] = r; print("E2", k, r, flush=True)
# E3 alpha/beta sweep (Starry Night) + snapshots of the 1e-3 run for the optimisation-in-progress shot
res["E3"] = {}
for ab in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
    x, r, sh = synth(content=photo, style=vg, s_layers=STY, ab=ab, snaps=(1, 5, 10, 20, 40, 80, 160) if ab == 1e-3 else ())
    save(x, f"E3_{ab:g}"); res["E3"][f"{ab:g}"] = r; print("E3", ab, {k: v for k, v in r.items() if k != "hist"}, flush=True)
    for n, s in sh.items(): save(s, f"E3_snap_{n:03d}")
# E4 max pooling
x, r, _ = synth(content=photo, style=vg, s_layers=STY, ab=1e-3, pool="max"); save(x, "E4_max"); res["E4"] = r; print("E4 max", {k: v for k, v in r.items() if k != "hist"}, flush=True)
# E5 separation: swap the photo's quadrants (same pieces, new arrangement)
with torch.no_grad():
    H, Wd = photo.shape[2] // 2, photo.shape[3] // 2
    sw = photo.clone(); sw[:, :, :H, :Wd], sw[:, :, H:2 * H, Wd:2 * Wd] = photo[:, :, H:2 * H, Wd:2 * Wd].clone(), photo[:, :, :H, :Wd].clone()
    sw[:, :, :H, Wd:2 * Wd], sw[:, :, H:2 * H, :Wd] = photo[:, :, H:2 * H, :Wd].clone(), photo[:, :, :H, Wd:2 * Wd].clone(); save(sw, "E5_swapped")
    fp, fs_, fv = feats(photo, ["conv4_2"] + STY), feats(sw, ["conv4_2"] + STY), feats(vg[:, :, :photo.shape[2], :photo.shape[3]] if vg.shape[2] >= photo.shape[2] else F.interpolate(vg, size=photo.shape[2:]), ["conv4_2"] + STY)
    res["E5"] = {"content_swap": float(L_content(fs_["conv4_2"], fp["conv4_2"])), "content_painting": float(L_content(fv["conv4_2"], fp["conv4_2"])),
                 "style_swap": float(sum(E_style(fs_[l], gram(fp[l])[0]) for l in STY) / 5), "style_painting": float(sum(E_style(fv[l], gram(fp[l])[0]) for l in STY) / 5)}
    print("E5", res["E5"], flush=True)
# E6 the other paintings
res["E6"] = {}
for k in ("turner", "munch", "kandinsky"):
    if imgs.get(k) is None: continue
    x, r, _ = synth(content=photo, style=imgs[k], s_layers=STY, ab=1e-3); save(x, f"E6_{k}"); r.pop("hist"); res["E6"][k] = r; print("E6", k, r, flush=True)
(out / "result.json").write_text(json.dumps(res))
api = HfApi(token=os.environ["HF_TOKEN"]); api.upload_folder(folder_path="out", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model", path_in_repo="neuralstyle/exp1")
print("UPLOADED_EXP", flush=True)
pathlib.Path("sim").mkdir(exist_ok=True); pathlib.Path("sim/result.json").write_text(json.dumps(res)); pathlib.Path("script").mkdir(exist_ok=True)
del vgg; torch.cuda.empty_cache()

# ======== narration ========
exec(compile('"""Narration for Gatys, Ecker, Bethge 2015, A Neural Algorithm of Artistic Style. Writes script/narration.json.\nch7 numbers come from sim/result.json (scripts/_colab_style_src.py): our own test, not from the paper. Without it the\nfile is marked draft and ch7 uses placeholders."""\nimport json, os\nW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()\ndef say(n):\n    n = int(round(n))\n    if n <= 20: return W[n]\n    t = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}\n    if n < 100: return t[n // 10] + ("" if n % 10 == 0 else " " + W[n % 10])\n    if n < 1000: return W[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + say(n % 100))\n    if n < 1_000_000: return say(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + say(n % 1000))\n    return str(n)\ndef dec(x, k=1): s = f"{x:.{k}f}".split("."); return say(int(s[0])) + " point " + " ".join(W[int(c)] for c in s[1])\nDRAFT = not os.path.exists("sim/result.json")\nif DRAFT:\n    print("DRAFT: sim/result.json missing, our-test numbers are placeholders")\n    R = dict(E1={l: dict(pixel_rmse=v) for l, v in zip(["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"], [.01, .02, .04, .1, .15])},\n             E3={"0.001": dict(secs=40)}, E5=dict(content_swap=2e6, content_painting=3e6, style_swap=1.0, style_painting=50.0))\nelse:\n    R = json.load(open("sim/result.json", encoding="utf-8"))\nE1, E5 = R["E1"], R["E5"]\npct = lambda l: E1[l]["pixel_rmse"] * 100\ncs = E5["content_swap"] / E5["content_painting"] * 100; ss = E5["style_swap"] / E5["style_painting"] * 100\nC = [\n("ch1", "Hook: one photo, five painters", "1 photo × 5 paintings", [\n "In twenty fifteen, three researchers in Tübingen took a photograph of their town, the Neckar riverfront, and repainted it as Turner, as van Gogh, as Munch, as Picasso and as Kandinsky.",\n "No artist touched the pictures. A neural network trained only to recognise objects did it, by pulling an image apart into two things: what is in it, and how it is painted.",\n "A Neural Algorithm of Artistic Style, by Leon Gatys, Alexander Ecker and Matthias Bethge, started the whole field of neural style transfer. Its key claim fits in one sentence: in such a network, content and style are separable."]),\n("ch2", "Inside a recognition network", "16 conv layers, 64 → 512 filters", [\n "The network is VGG nineteen, trained to name objects in photos. The paper uses its sixteen convolutional layers and five pooling layers, and throws away the parts that output a label.",\n "Each layer is a bank of filters. Every filter slides over the image and leaves a feature map: where in the picture it found its pattern. Early layers have sixty four filters, the deepest have five hundred twelve.",\n "As you go deeper, the maps get smaller and the patterns get bigger and more abstract, from edges and colours to textures, parts and whole objects."]),\n("ch3", "What a layer remembers", "start from white noise", [\n "How much of the picture does one layer keep? The paper\'s test is simple. Start from white noise and change it, pixel by pixel, by gradient descent, until its responses in that layer match the photo\'s.",\n "The loss is just the squared difference between the two sets of feature maps, equation one. From the lower layers, the reconstruction is almost perfect.",\n "From the higher layers, the exact pixels are lost, but the objects and their arrangement survive. The paper calls these higher responses the content of the image."]),\n("ch4", "Style is a Gram matrix", "G = F Fᵀ: which filters fire together", [\n "For style, the paper borrows a trick from the authors\' own work on textures. Take a layer\'s feature maps and ask, for every pair of filters, how strongly they fire together.",\n "That is the Gram matrix: each filter\'s map times each other filter\'s map, summed over every position in the image. With five hundred twelve filters, it is a five hundred twelve by five hundred twelve table.",\n "Because it sums over positions, it forgets where things are. It keeps colours, brush strokes and local patterns, but not the layout. That is exactly what we mean by style."]),\n("ch5", "Rebuilding style alone", "layers 1 → 1–5", [\n "Run the same trick on style. Start from noise and match only the Gram matrices of a painting. What comes out is a texture: the painting\'s colours and strokes, with no scene at all.",\n "Matching only the first layer gives small specks of colour. Adding deeper layers makes the structures grow, because deeper filters see larger patches and more complex patterns.",\n "The paper finds the most appealing results come from matching style all the way up, in five layers from conv one one to conv five one."]),\n("ch6", "Mixing the two", "α/β = 10⁻³", [\n "Now combine them. Start from noise and minimise one loss with two terms: alpha times the content loss against the photo, in layer conv four two, plus beta times the style loss against the painting, in five layers.",\n "The ratio alpha over beta sets the balance. For most of the paper\'s pictures it is one in a thousand, for Picasso and Kandinsky one in ten thousand.",\n "Push it towards style and you get the painting\'s texture with no trace of the town. Push it towards content and you get the photo, barely tinted. The authors admit no image satisfies both constraints perfectly."]),\n("ch7", "Our test", f"conv1 {pct(\'conv1_1\'):.1f}% → conv5 {pct(\'conv5_1\'):.0f}% pixel error", [\n f"We ran the method ourselves, on VGG nineteen and the same Tübingen photo. Rebuilt from conv one one, the photo comes back with {dec(pct(\'conv1_1\'))} percent pixel error. From conv five one, {say(pct(\'conv5_1\'))} percent: the town is there, the pixels are not.",\n f"Then a check on the claim of separation. Swap the four quarters of the photo: same pieces, new layout. Measured against the photo, the content distance jumps to {say(cs)} percent of what a whole different painting scores, but the style distance stays at only {say(ss)} percent.",\n f"Finally the mix, with Starry Night, at one in a thousand. The paper gives no optimiser or step count, so we used {"one thousand" if R.get("iters") == 1000 else "three hundred"} iterations of L-BFGS. Each picture took about {say(R[\'E3\'][\'0.001\'][\'secs\'])} seconds on a cloud GPU."]),\n("ch8", "Limits and legacy", "one optimisation per image", [\n "The limits. Every image is a slow optimisation from noise. The paper reports no numbers at all, only pictures, and gives no optimiser, step count or image size. And content and style are never fully separated.",\n "A year later, feed forward networks learned to do the same in a single pass, and later methods matched style with simple statistics like means and variances. The Gram matrix idea runs through all of them.",\n "So remember three things. A recognition network\'s deep layers hold content. Correlations between its filters, the Gram matrix, hold style. And one loss with two terms trades one against the other. Next up: Visualizing and Understanding Convolutional Networks."]),\n]\njson.dump({"draft": DRAFT, "title": "A Neural Algorithm of Artistic Style", "voice": "A_lab_host (Qwen3-TTS-12Hz-1.7B-Base clone)",\n           "chapters": [{"id": i, "name": n, "hero": h, "shots": [{"id": f"S0{k+1}", "pad_sec": 0.35, "tool": "mixed", "visual": "", "text": t} for k, t in enumerate(s)]} for i, n, h, s in C]},\n          open("script/narration.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)\nw = sum(len(t.split()) for _, _, _, s in C for t in s); print(w, "words, about", round(w / 2.55), "s")\n', "make_narration", "exec"))
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="script/narration.json", path_in_repo="neuralstyle/exp1/narration.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
# ======== TTS ========
# ch7 narration numbers changed with the rerun: drop its cached shots so they are spoken again
from huggingface_hub import HfApi as _H
_have = set(_H(token=os.environ["HF_TOKEN"]).list_repo_files("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model"))
_old = [f"neuralstyle/{d}/ch7_S0{n}.{e}" for n in (1, 2, 3) for d, e in (("shots", "wav"), ("words", "json"))]
_old = [f for f in _old if f in _have]
if _old: _H(token=os.environ["HF_TOKEN"]).delete_files("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", delete_patterns=_old, repo_type="model"); print("dropped cached", _old, flush=True)
exec(compile('\nimport difflib, inspect, json, os, re, subprocess, sys, time\nfrom pathlib import Path\n\nSHOTS = [{"key": f"{c[\'id\']}_{s[\'id\']}", "text": s["text"]} for c in json.load(open("script/narration.json", encoding="utf-8"))["chapters"] for s in c["shots"]]\nREF_TEXT = "A thirty-five-billion-parameter model shouldn\'t even fit on an eight-gigabyte laptop GPU. Yet right now, this RTX 3070 Ti is streaming it at one hundred and eight tokens per second. No cloud cluster, no quantization collapse — just binary expert slicing and pure memory physics."\nREPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"\nPREFIX = "neuralstyle"\n\ndef run(cmd):\n    print(">>>", cmd, flush=True)\n    rc = subprocess.call(cmd, shell=True)\n    if rc: sys.exit(rc)\n\nrun("nvidia-smi --query-gpu=name,memory.total --format=csv")\n\ntok = os.environ["HF_TOKEN"].strip()\n\nimport numpy as np, soundfile as sf, torch\nfrom huggingface_hub import HfApi, hf_hub_download\nfrom qwen_tts import Qwen3TTSModel\nfrom transformers import pipeline\n\nref = hf_hub_download("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", "A_lab_host.wav", token=tok)\nout = Path("/content/narr"); (out / "shots").mkdir(parents=True, exist_ok=True); (out / "words").mkdir(exist_ok=True)\n\ndtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\ntts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=dtype, attn_implementation="sdpa")\nsig = inspect.signature(tts.generate_voice_clone); print("generate_voice_clone", sig, flush=True)\nprompt = None\nif hasattr(tts, "create_voice_clone_prompt"):\n    try:\n        prompt = tts.create_voice_clone_prompt(ref_audio=ref, ref_text=REF_TEXT)\n        print("using cached voice_clone_prompt", flush=True)\n    except Exception as e:\n        print("prompt cache failed:", e, flush=True)\n\ndef synth(text, seed):\n    torch.manual_seed(seed); np.random.seed(seed)\n    kw = dict(text=text, language="English")\n    if prompt is not None and "voice_clone_prompt" in sig.parameters: kw["voice_clone_prompt"] = prompt\n    else: kw.update(ref_audio=ref, ref_text=REF_TEXT)\n    wavs, sr = tts.generate_voice_clone(**kw)\n    return np.asarray(wavs[0], dtype=np.float32), sr\n\nasr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16, device="cuda:0", chunk_length_s=30)\nNUMW = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion point percent and a".split())\ndef norm(s):\n    toks = re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-/]", " ", s.lower())).split()\n    return [t for t in toks if t not in NUMW and not re.search(r"[0-9]", t)]\n\nfrom math import gcd\nfrom scipy.signal import resample_poly\ndef transcribe(wav, sr, text):\n    g = gcd(16000, sr)\n    a16 = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)\n    r = asr({"raw": a16, "sampling_rate": 16000}, return_timestamps="word", generate_kwargs={"language": "en"})\n    ws = [{"w": c["text"].strip(), "s": round(float(c["timestamp"][0]), 3), "e": round(float(c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0] + 0.3), 3)} for c in r["chunks"]]\n    sim = difflib.SequenceMatcher(None, norm(text), norm(" ".join(w["w"] for w in ws))).ratio()\n    return ws, sim\n\nreport = {}\napi = HfApi(token=tok)\napi.create_repo(REPO, repo_type="model", private=True, exist_ok=True)\nhave = set(api.list_repo_files(REPO, repo_type="model"))\nfor sh in SHOTS:\n    k = sh["key"]\n    if f"{PREFIX}/shots/{k}.wav" in have and f"{PREFIX}/words/{k}.json" in have:\n        jw = json.loads(Path(hf_hub_download(REPO, f"{PREFIX}/words/{k}.json", token=tok)).read_text())\n        wv, wsr = sf.read(hf_hub_download(REPO, f"{PREFIX}/shots/{k}.wav", token=tok))\n        sf.write(out / "shots" / f"{k}.wav", wv, wsr); (out / "words" / f"{k}.json").write_text(json.dumps(jw, indent=1))\n        report[k] = {"seed": jw["seed"], "sim": round(jw["sim"], 3), "dur": round(len(wv) / wsr, 2)}\n        print(f"{k} resumed from HF", flush=True); continue\n    best = None\n    for seed in (11, 23, 37):\n        t0 = time.time()\n        wav, sr = synth(sh["text"], seed)\n        ws, sim = transcribe(wav, sr, sh["text"])\n        dur = len(wav) / sr; wps = len(sh["text"].split()) / max(dur, 0.1)\n        print(f"{sh[\'key\']} seed={seed} sim={sim:.3f} dur={dur:.1f}s wps={wps:.2f} ({time.time()-t0:.0f}s)", flush=True)\n        score = sim - (0.2 if wps < 1.6 or wps > 3.4 else 0)\n        if best is None or score > best[0]: best = (score, sim, seed, wav, sr, ws)\n        if sim >= 0.9 and 1.6 <= wps <= 3.4: break\n    _, sim, seed, wav, sr, ws = best\n    sf.write(out / "shots" / f"{sh[\'key\']}.wav", wav, sr)\n    (out / "words" / f"{sh[\'key\']}.json").write_text(json.dumps({"seed": seed, "sim": sim, "sr": sr, "words": ws}, indent=1))\n    report[sh["key"]] = {"seed": seed, "sim": round(sim, 3), "dur": round(len(wav) / sr, 2)}\n    for sub, ext in (("shots", "wav"), ("words", "json")):\n        try: api.upload_file(path_or_fileobj=str(out / sub / f"{k}.{ext}"), path_in_repo=f"{PREFIX}/{sub}/{k}.{ext}", repo_id=REPO, repo_type="model")\n        except Exception as e: print("partial upload failed", k, e, flush=True)\n\n(out / "report.json").write_text(json.dumps(report, indent=1))\nprint(json.dumps(report, indent=1), flush=True)\napi.upload_folder(folder_path=str(out), repo_id=REPO, repo_type="model", path_in_repo=PREFIX)\nprint("UPLOADED", REPO, PREFIX, flush=True)\n', "tts", "exec"))
