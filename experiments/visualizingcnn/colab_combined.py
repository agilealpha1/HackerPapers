import subprocess as _sp; _sp.call("pip install -q -U qwen-tts soundfile huggingface_hub", shell=True)
# Our own test (not from the paper) for Zeiler & Fergus 2013, "Visualizing and Understanding Convolutional Networks".
# Runs on a Colab GPU. Model: torchvision AlexNet (IMAGENET1K_V1), the network the paper starts from (their ZFNet is a
# modified AlexNet; its weights were never released). Images: Imagenette (fast.ai's 10-class ImageNet subset), val split.
#   E1 deconvnet (Sec. 2.1): top-9 activations of a few feature maps in layers 1-5, each projected to pixels with
#      switch unpooling -> relu -> transposed filters (Fig. 2 analogue), plus the image patches
#   E2 occlusion sensitivity (Sec. 4.2, Fig. 7): grey square slid over 3 images; P(true class), most likely label and the
#      total activity of the strongest layer-5 map, per square position
#   E3 invariance (Sec. 4, Fig. 5): vertical shift, scale, rotation of 5 images; relative change of layer-1 and layer-7
#      feature vectors and P(true class)
#   E4 layer-1 filters of AlexNet (11x11, stride 4: the filters the paper criticises in Fig. 6b)
import io, json, math, os, pathlib, subprocess, tarfile, time, urllib.request
import numpy as np, torch, torch.nn.functional as F, torchvision
from PIL import Image
from huggingface_hub import HfApi
torch.manual_seed(0); np.random.seed(0)
dev = "cuda"
out = pathlib.Path("out"); out.mkdir(exist_ok=True)
t_all = time.time()
# ---------- data ----------
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
if not pathlib.Path("imagenette2-320").exists():
    urllib.request.urlretrieve(URL, "in.tgz"); tarfile.open("in.tgz").extractall(".", filter="data")
WN = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
      "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
files = sorted((p, WN[p.parent.name]) for p in pathlib.Path("imagenette2-320/val").glob("*/*.JPEG"))
rng = np.random.default_rng(0); sel = rng.choice(len(files), size=min(2000, len(files)), replace=False); files = [files[i] for i in sorted(sel)]
weights = torchvision.models.AlexNet_Weights.IMAGENET1K_V1; CAT = weights.meta["categories"]
net = torchvision.models.alexnet(weights=weights).to(dev).eval()
for p in net.parameters(): p.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
def load(p, size=224):
    im = Image.open(p).convert("RGB"); s = 256 / min(im.size); im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    l, t = (im.width - size) // 2, (im.height - size) // 2; return im.crop((l, t, l + size, t + size))
toT = lambda im: (torchvision.transforms.functional.to_tensor(im).to(dev) - MEAN) / STD
FE = list(net.features)  # conv1 relu pool conv2 relu pool conv3 relu conv4 relu conv5 relu pool
RELU_AT = {1: 1, 2: 4, 3: 7, 4: 9, 5: 11}  # layer -> index of its relu in net.features
def forward_feats(x, upto):
    sw = {}; h = x
    for i, m in enumerate(FE[:upto + 1]):
        if isinstance(m, torch.nn.MaxPool2d): sizes = h.shape[-2:]; h, idx = F.max_pool2d(h, m.kernel_size, m.stride, return_indices=True); sw[i] = (idx, sizes)
        else:
            if isinstance(m, torch.nn.Conv2d): sw[("in", i)] = h.shape[-1]
            h = m(h)
    return h, sw
def deconv(top, sw, frm):
    """Sec. 2.1: from the relu output of FE[frm], go down: conv -> transposed filter; relu -> relu; pool -> switch unpool."""
    h = top
    for i in range(frm, -1, -1):
        m = FE[i]
        if isinstance(m, torch.nn.Conv2d):
            k, st, pd = m.kernel_size[0], m.stride[0], m.padding[0]
            op = sw[("in", i)] - ((h.shape[-1] - 1) * st - 2 * pd + k)   # e.g. conv1: 55 -> 223, needs 1 more to reach 224
            h = F.conv_transpose2d(h, m.weight, stride=m.stride, padding=m.padding, output_padding=op)
        elif isinstance(m, torch.nn.ReLU): h = F.relu(h)
        else: idx, sz = sw[i]; h = F.max_unpool2d(h, idx, m.kernel_size, m.stride, output_size=sz)
    return h
def logits_of(x): return net(x)
# ---------- pass over the images: per-map max activation, layer 1..5 ----------
t0 = time.time(); MAXA = {l: [] for l in RELU_AT}; LOC = {l: [] for l in RELU_AT}; PRED = []
B = 50
for b in range(0, len(files), B):
    x = torch.stack([toT(load(p)) for p, _ in files[b:b + B]])
    h = x
    for i, m in enumerate(FE):
        h = m(h)
        for l, ri in RELU_AT.items():
            if i == ri:
                v, a = h.flatten(2).max(2); MAXA[l].append(v.cpu()); LOC[l].append(a.cpu())
    PRED.append(net(x).softmax(1).cpu())
MAXA = {l: torch.cat(v) for l, v in MAXA.items()}; LOC = {l: torch.cat(v) for l, v in LOC.items()}; PRED = torch.cat(PRED)
labels = torch.tensor([y for _, y in files]); top1 = float((PRED.argmax(1) == labels).float().mean())
print(f"pass over {len(files)} images: {time.time()-t0:.1f}s, top-1 on these {top1:.3f}", flush=True)
# ---------- E1: top-9 projections ----------
RF = {1: 11, 2: 51, 3: 99, 4: 131, 5: 163}  # receptive field in pixels (AlexNet)
NMAP = 4
def to_img(t):  # normalise a reconstruction for display (contrast enhanced, as the paper says for its figures)
    t = t[0].detach().cpu().numpy().transpose(1, 2, 0); t = t - t.mean(); s = np.abs(t).max() + 1e-8
    return Image.fromarray(np.uint8(np.clip(t / s * 0.5 + 0.5, 0, 1) * 255))
E1 = {}
for l, ri in RELU_AT.items():
    C = MAXA[l].shape[1]
    # pick NMAP maps among the 25% most active (seeded), so we don't show dead maps
    strong = torch.argsort(MAXA[l].mean(0), descending=True)[:max(NMAP, C // 4)].numpy()
    maps = sorted(rng.choice(strong, NMAP, replace=False).tolist())
    E1[l] = []
    rs = RF[l]; tile = 64
    for c in maps:
        top = torch.argsort(MAXA[l][:, c], descending=True)[:9].tolist()
        rec_t, pat_t = Image.new("RGB", (3 * tile, 3 * tile)), Image.new("RGB", (3 * tile, 3 * tile))
        for k, n in enumerate(top):
            im = load(files[n][0]); x = toT(im)[None]
            h, sw = forward_feats(x, ri)
            a = torch.zeros_like(h); flat = LOC[l][n, c].item(); W_ = h.shape[-1]; yy, xx = divmod(flat, W_)
            a[0, c, yy, xx] = h[0, c, yy, xx]   # keep only this one activation, as in Sec. 2.1
            r = deconv(a, sw, ri)
            e = r[0].abs().sum(0); tot = e.sum() + 1e-8
            gy, gx = torch.meshgrid(torch.arange(224, device=dev), torch.arange(224, device=dev), indexing="ij")
            cy, cx = float((e * gy).sum() / tot), float((e * gx).sum() / tot)
            L = int(np.clip(cx - rs / 2, 0, 224 - rs)); T = int(np.clip(cy - rs / 2, 0, 224 - rs))
            ri_ = to_img(r).crop((L, T, L + rs, T + rs)).resize((tile, tile), Image.LANCZOS)
            pi_ = im.crop((L, T, L + rs, T + rs)).resize((tile, tile), Image.LANCZOS)
            rec_t.paste(ri_, ((k % 3) * tile, (k // 3) * tile)); pat_t.paste(pi_, ((k % 3) * tile, (k // 3) * tile))
        rec_t.save(out / f"E1_L{l}_m{c}_rec.png"); pat_t.save(out / f"E1_L{l}_m{c}_pat.png")
        E1[l].append(dict(map=c, top_act=[round(float(MAXA[l][n, c]), 2) for n in top],
                          classes=[CAT[files[n][1]] for n in top]))
    print("E1 layer", l, "maps", maps, flush=True)
# ---------- E2: occlusion ----------
SQ, ST = 56, 8
pos = list(range(0, 224 - SQ + 1, ST)); G = len(pos)
grey = ((torch.tensor([0.5, 0.5, 0.5], device=dev)[:, None, None] - MEAN) / STD)
E2 = []
cand = {}
for n, (p, y) in enumerate(files):
    if PRED[n].argmax().item() == y and PRED[n, y] > 0.9: cand.setdefault(y, []).append(n)
pick_cls = [217, 497, 566] if all(k in cand for k in (217, 497, 566)) else sorted(cand, key=lambda k: -len(cand[k]))[:3]
for y in pick_cls:
    n = cand[y][0]; im = load(files[n][0]); x = toT(im)
    with torch.no_grad():
        h5 = x[None]
        for i, m in enumerate(FE[:12]): h5 = m(h5)
        strongest = int(h5[0].flatten(1).sum(1).argmax())
        base_act = float(h5[0, strongest].sum())
        # deconvnet projection of this map's strongest activation on this image (the ch1 hero's lit patch)
        hh, sw = forward_feats(x[None], 11); keep = torch.zeros_like(hh); fl = int(hh[0, strongest].flatten().argmax()); yy, xx = divmod(fl, hh.shape[-1])
        keep[0, strongest, yy, xx] = hh[0, strongest, yy, xx]; rec = deconv(keep, sw, 11); to_img(rec).save(out / f"E2_rec_{y}.png")
        e = rec[0].abs().sum(0); tot = e.sum() + 1e-8; gy, gx = torch.meshgrid(torch.arange(224, device=dev), torch.arange(224, device=dev), indexing="ij")
        rec_c = [float((e * gx).sum() / tot), float((e * gy).sum() / tot)]
    P = np.zeros((G, G)); ACT = np.zeros((G, G)); TOP = np.zeros((G, G), dtype=int)
    batch = []
    for gi, ty in enumerate(pos):
        for gj, tx in enumerate(pos):
            xo = x.clone(); xo[:, ty:ty + SQ, tx:tx + SQ] = grey; batch.append(xo)
    batch = torch.stack(batch)
    with torch.no_grad():
        for b in range(0, len(batch), 128):
            xb = batch[b:b + 128]; h = xb
            for i, m in enumerate(FE[:12]): h = m(h)
            act = h[:, strongest].flatten(1).sum(1).cpu().numpy()
            pr = net(xb).softmax(1).cpu()
            for k in range(len(xb)):
                g = b + k; P.flat[g] = float(pr[k, y]); ACT.flat[g] = act[k] / base_act; TOP.flat[g] = int(pr[k].argmax())
    im.save(out / f"E2_img_{y}.png")
    labs, cnt = np.unique(TOP, return_counts=True)
    E2.append(dict(cls=y, name=CAT[y], p0=float(PRED[n, y]), strongest_map=strongest, square=SQ, stride=ST, pos=pos,
                   P=np.round(P, 4).tolist(), act=np.round(ACT, 4).tolist(), top=TOP.tolist(),
                   top_names={int(k): CAT[int(k)] for k in labs}, top_counts={int(k): int(c) for k, c in zip(labs, cnt)},
                   rec_center=rec_c, p_min=float(P.min()), p_min_at=[int(v) for v in np.unravel_index(P.argmin(), P.shape)], act_min=float(ACT.min())))
    print("E2", CAT[y], "p0", round(float(PRED[n, y]), 3), "min P", round(float(P.min()), 3), flush=True)
# ---------- E3: invariance ----------
def feat17(x):
    with torch.no_grad():
        h = x
        for i, m in enumerate(FE):
            h = m(h)
            if i == 1: l1 = h.flatten(1)
        h = net.avgpool(h).flatten(1); c = net.classifier
        h = c[2](c[1](c[0](h))); h = c[5](c[4](c[3](h)))  # fc6 -> relu -> fc7 -> relu
        return l1, h, net(x).softmax(1)
def big(p):
    im = Image.open(p).convert("RGB"); s = 352 / min(im.size); im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    return im
def crop_c(im, dx=0, dy=0, sc=1.0, rot=0.0):
    im2 = im.rotate(rot, resample=Image.BILINEAR, fillcolor=(124, 116, 104)) if rot else im
    w = 224 / sc; cx, cy = im2.width / 2 - dx / sc, im2.height / 2 - dy / sc
    return im2.crop((round(cx - w / 2), round(cy - w / 2), round(cx + w / 2), round(cy + w / 2))).resize((224, 224), Image.BILINEAR)
inv_imgs = [cand[k][1] for k in list(cand)[:5] if len(cand[k]) > 1][:5]
SHIFT = list(range(-60, 61, 10)); SCALE = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]; ROT = list(range(0, 360, 10))
E3 = dict(shift=SHIFT, scale=SCALE, rot=ROT, images=[])
for n in inv_imgs:
    y = files[n][1]; im = big(files[n][0]); r = {}
    base = feat17(toT(crop_c(im))[None])
    for kind, vals in (("shift", SHIFT), ("scale", SCALE), ("rot", ROT)):
        xs = torch.stack([toT(crop_c(im, dy=v if kind == "shift" else 0, sc=v if kind == "scale" else 1.0, rot=v if kind == "rot" else 0)) for v in vals])
        l1, l7, pr = feat17(xs)
        r[kind] = dict(d1=((l1 - base[0]).norm(dim=1) / base[0].norm()).cpu().numpy().round(4).tolist(),
                       d7=((l7 - base[1]).norm(dim=1) / base[1].norm()).cpu().numpy().round(4).tolist(),
                       p=pr[:, y].cpu().numpy().round(4).tolist())
    crop_c(im).save(out / f"E3_img_{y}.png")
    E3["images"].append(dict(cls=y, name=CAT[y], **r))
print("E3 done", flush=True)
# ---------- E4: AlexNet layer-1 filters ----------
w = net.features[0].weight.detach().cpu()  # 64 x 3 x 11 x 11
tiles = []
for f in w:
    f = f - f.mean(); f = f / (f.abs().max() + 1e-8) * 0.5 + 0.5; tiles.append(f.permute(1, 2, 0).numpy())
sz = 11; grid = np.ones((8 * (sz + 1) + 1, 8 * (sz + 1) + 1, 3)) * 0.06
for k, t in enumerate(tiles): i, j = divmod(k, 8); grid[1 + i * (sz + 1):1 + i * (sz + 1) + sz, 1 + j * (sz + 1):1 + j * (sz + 1) + sz] = t
Image.fromarray(np.uint8(grid * 255)).resize((grid.shape[1] * 8, grid.shape[0] * 8), Image.NEAREST).save(out / "E4_conv1_filters.png")
# share of each filter's energy at high spatial frequency (|k| > half Nyquist): the paper's "mix of extremely high and low frequency"
spec = torch.fft.fftshift(torch.fft.fft2(w - w.mean((2, 3), keepdim=True)).abs() ** 2, dim=(-2, -1)).sum(1)
ky, kx = torch.meshgrid(torch.arange(11) - 5, torch.arange(11) - 5, indexing="ij"); hi = (ky ** 2 + kx ** 2).float().sqrt() > 2.5
hf = (spec[:, hi].sum(1) / spec.sum((1, 2))).numpy()
E4 = dict(n=int(w.shape[0]), size=11, stride=4, high_freq_share=np.round(hf, 3).tolist(),
          n_high=int((hf > 0.6).sum()), n_low=int((hf < 0.2).sum()), n_mid=int(((hf >= 0.2) & (hf <= 0.6)).sum()))
res = dict(gpu=torch.cuda.get_device_name(0), model="torchvision AlexNet IMAGENET1K_V1", data="Imagenette val (fast.ai), 2000 images",
           n_images=len(files), top1=round(top1, 4), E1={str(k): v for k, v in E1.items()}, E2=E2, E3=E3, E4=E4,
           secs=round(time.time() - t_all, 1))
(out / "result.json").write_text(json.dumps(res))
api = HfApi(token=os.environ["HF_TOKEN"]); api.upload_folder(folder_path="out", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model", path_in_repo="visualizingcnn/exp1")
print("UPLOADED_EXP", flush=True)
pathlib.Path("sim").mkdir(exist_ok=True); pathlib.Path("sim/result.json").write_text(json.dumps(res)); pathlib.Path("script").mkdir(exist_ok=True)
del net; torch.cuda.empty_cache()

# ======== narration ========
exec(compile('"""Narration for Zeiler & Fergus 2013, Visualizing and Understanding Convolutional Networks. Writes script/narration.json.\nch7 numbers come from sim/result.json (scripts/_colab_zf_src.py): our own test, not from the paper. Without it the\nfile is marked draft and ch7 uses placeholders."""\nimport json, os\nW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()\ndef say(n):\n    n = int(round(n))\n    if n <= 20: return W[n]\n    t = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}\n    if n < 100: return t[n // 10] + ("" if n % 10 == 0 else " " + W[n % 10])\n    if n < 1000: return W[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + say(n % 100))\n    if n < 1_000_000: return say(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + say(n % 1000))\n    return str(n)\ndef dec(x, k=1): s = f"{x:.{k}f}".split("."); return say(int(s[0])) + " point " + " ".join(W[int(c)] for c in s[1])\ndef pct(x): return dec(x * 100) if x < 0.1 else say(x * 100)\nDRAFT = not os.path.exists("sim/result.json")\nif DRAFT:\n    print("DRAFT: sim/result.json missing, our-test numbers are placeholders")\n    R = dict(n_images=2000, E2=[dict(name="English springer", p0=0.98, p_min=0.05)],\n             E3=dict(shift=list(range(-60, 61, 10)), rot=list(range(0, 360, 10)),\n                     images=[dict(shift=dict(d1=[0.6] * 13, d7=[0.2] * 13), rot=dict(p=[0.9] + [0.3] * 35))]))\nelse:\n    R = json.load(open("sim/result.json", encoding="utf-8"))\nE2 = R["E2"][0]; E3 = R["E3"]; SH = E3["shift"].index(20); RT = E3["rot"].index(90)\navg = lambda f: sum(f(i) for i in E3["images"]) / len(E3["images"])\nd1 = avg(lambda i: i["shift"]["d1"][SH]); d7 = avg(lambda i: i["shift"]["d7"][SH])\np_r0 = avg(lambda i: i["rot"]["p"][0]); p_r90 = avg(lambda i: i["rot"]["p"][RT])\nname = E2["name"].replace("English springer", "English springer spaniel")\nC = [\n("ch1", "Hook: a microscope for convnets", "16.4% vs 26.1%", [\n "In twenty twelve, a convolutional network won the ImageNet challenge with sixteen point four percent error. Second place had twenty six point one. It worked, and nobody could say why.",\n "A year later, Matthew Zeiler and Rob Fergus at New York University built a microscope for it. Pick one activation deep inside the network, run it backwards, and see the pixels that caused it.",\n "Visualizing and Understanding Convolutional Networks used that view to find flaws in the winning network, fix them, and beat it."]),\n("ch2", "The network under the microscope", "224 → 96 filters, 7 × 7, stride 2", [\n "Their network has eight layers: five convolutional, then two fully connected, then a softmax over a thousand classes. A two hundred twenty four pixel image meets ninety six filters of seven by seven, moving two pixels at a time.",\n "Each layer filters, rectifies with a relu, and in some layers max pools and normalises. The last convolutional layer hands six by six by two hundred fifty six numbers, nine thousand two hundred sixteen, to the classifier.",\n "Trained on one point three million ImageNet images for seventy epochs, it took about twelve days on a single GTX five eighty."]),\n("ch3", "Running a layer backwards", "unpool → rectify → filter", [\n "To look inside, they attach a deconvnet to every layer. Pick one activation, set every other activation in that layer to zero, and go back down.",\n "Each step down has three parts: unpool, rectify, filter. Max pooling throws away where the maximum was, so on the way up the network records it in switches, and on the way down unpooling puts each value back in its place.",\n "Then a relu, and the same filters transposed, flipped vertically and horizontally. Repeat until you reach pixels. What comes out is not a sample from the model, but the part of this image that caused the activation."]),\n("ch4", "What each layer sees", "edges → textures → parts → objects", [\n "Do this for the nine strongest activations of one feature map across the validation set, and the layers reveal a hierarchy.",\n "Layer two responds to corners and edge colour combinations. Layer three to textures, like mesh patterns and text. Layer four is more class specific: dog faces, bird legs. Layer five shows whole objects in many poses.",\n "Watching training, the lower layers settle within a few epochs, but the upper layers only develop after forty to fifty. A reason to let models train until they converge."]),\n("ch5", "Fixing the champion", "11 × 11 stride 4 → 7 × 7 stride 2", [\n "The same view diagnosed Krizhevsky\'s winning network. Its first layer filters were a mix of very high and very low frequencies, with little in between, and some were dead.",\n "Its second layer showed aliasing, caused by the large stride of four in the first layer. So they shrank the first filters from eleven by eleven to seven by seven, and cut the stride to two.",\n "The new model beat Krizhevsky\'s single network by one point seven percent in test top five error, and an ensemble reached fourteen point eight percent."]),\n("ch6", "Cover it up", "grey square: Pomeranian → tennis ball", [\n "Is the network looking at the object, or just at the background? Slide a grey square over the image and watch the classifier.",\n "Cover the Pomeranian\'s face and the probability of Pomeranian drops sharply. Cover the face but not the ball, and the network answers tennis ball.",\n "The strongest layer five map behaves the same way: its activity falls when the square covers the structure its projection shows. The pictures point at real evidence."]),\n("ch7", "Our test", f"{E2[\'p0\']*100:.0f}% → {E2[\'p_min\']*100:.0f}% with one grey square", [\n f"We rebuilt the deconvnet ourselves, on the original AlexNet, since the paper\'s own weights were never released, and ran it over {say(R[\'n_images\'])} ImageNet images. The projections grow from small edges and colour blobs in layer one to large object parts in layer five.",\n f"Then the grey square. On an {name}, the network is {pct(E2[\'p0\'])} percent sure. With the square in the worst place, that drops to {pct(E2[\'p_min\'])} percent.",\n f"Finally, shift an image down by twenty pixels. Layer one\'s features change by {say(d1 * 100)} percent, layer seven\'s by only {say(d7 * 100)}. Rotate it by ninety degrees, and the probability of the right answer falls from {say(p_r0 * 100)} to {say(p_r90 * 100)} percent, averaged over five images."]),\n("ch8", "Limits and legacy", "depth matters", [\n "The paper also cut its network apart. Removing the two fully connected layers only hurt a little, though they hold most of the parameters. Removing two middle convolutional layers as well left four layers, and the top five error nearly tripled. Depth mattered.",\n "The features also travel. Retraining only the classifier, the ImageNet network beat the best Caltech two fifty six result, seventy four point two percent against fifty five point two, and with just six images per class it beat the best method using ten times as many.",\n "The limits: each projection explains one activation on one image, not the whole decision. So remember three things. A deconvnet maps one activation back to pixels. The layers climb from edges to objects. And seeing the features found the flaws that bought accuracy. Next up: Playing Atari with Deep Reinforcement Learning."]),\n]\njson.dump({"draft": DRAFT, "title": "Visualizing and Understanding Convolutional Networks", "voice": "A_lab_host (Qwen3-TTS-12Hz-1.7B-Base clone)",\n           "chapters": [{"id": i, "name": n, "hero": h, "shots": [{"id": f"S0{k+1}", "pad_sec": 0.35, "tool": "mixed", "visual": "", "text": t} for k, t in enumerate(s)]} for i, n, h, s in C]},\n          open("script/narration.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)\nprint("narration.json", sum(len(s.split()) for _, _, _, ss in C for s in ss), "words")\n', "make_narration", "exec"))
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="script/narration.json", path_in_repo="visualizingcnn/exp1/narration.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
# ======== TTS ========
exec(compile('\nimport difflib, inspect, json, os, re, subprocess, sys, time\nfrom pathlib import Path\n\nSHOTS = [{"key": f"{c[\'id\']}_{s[\'id\']}", "text": s["text"]} for c in json.load(open("script/narration.json", encoding="utf-8"))["chapters"] for s in c["shots"]]\nREF_TEXT = "A thirty-five-billion-parameter model shouldn\'t even fit on an eight-gigabyte laptop GPU. Yet right now, this RTX 3070 Ti is streaming it at one hundred and eight tokens per second. No cloud cluster, no quantization collapse — just binary expert slicing and pure memory physics."\nREPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"\nPREFIX = "visualizingcnn"\n\ndef run(cmd):\n    print(">>>", cmd, flush=True)\n    rc = subprocess.call(cmd, shell=True)\n    if rc: sys.exit(rc)\n\nrun("nvidia-smi --query-gpu=name,memory.total --format=csv")\n\ntok = os.environ["HF_TOKEN"].strip()\n\nimport numpy as np, soundfile as sf, torch\nfrom huggingface_hub import HfApi, hf_hub_download\nfrom qwen_tts import Qwen3TTSModel\nfrom transformers import pipeline\n\nref = hf_hub_download("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", "A_lab_host.wav", token=tok)\nout = Path("/content/narr"); (out / "shots").mkdir(parents=True, exist_ok=True); (out / "words").mkdir(exist_ok=True)\n\ndtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\ntts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=dtype, attn_implementation="sdpa")\nsig = inspect.signature(tts.generate_voice_clone); print("generate_voice_clone", sig, flush=True)\nprompt = None\nif hasattr(tts, "create_voice_clone_prompt"):\n    try:\n        prompt = tts.create_voice_clone_prompt(ref_audio=ref, ref_text=REF_TEXT)\n        print("using cached voice_clone_prompt", flush=True)\n    except Exception as e:\n        print("prompt cache failed:", e, flush=True)\n\ndef synth(text, seed):\n    torch.manual_seed(seed); np.random.seed(seed)\n    kw = dict(text=text, language="English")\n    if prompt is not None and "voice_clone_prompt" in sig.parameters: kw["voice_clone_prompt"] = prompt\n    else: kw.update(ref_audio=ref, ref_text=REF_TEXT)\n    wavs, sr = tts.generate_voice_clone(**kw)\n    return np.asarray(wavs[0], dtype=np.float32), sr\n\nasr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16, device="cuda:0", chunk_length_s=30)\nNUMW = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion point percent and a".split())\ndef norm(s):\n    toks = re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-/]", " ", s.lower())).split()\n    return [t for t in toks if t not in NUMW and not re.search(r"[0-9]", t)]\n\nfrom math import gcd\nfrom scipy.signal import resample_poly\ndef transcribe(wav, sr, text):\n    g = gcd(16000, sr)\n    a16 = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)\n    r = asr({"raw": a16, "sampling_rate": 16000}, return_timestamps="word", generate_kwargs={"language": "en"})\n    ws = [{"w": c["text"].strip(), "s": round(float(c["timestamp"][0]), 3), "e": round(float(c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0] + 0.3), 3)} for c in r["chunks"]]\n    sim = difflib.SequenceMatcher(None, norm(text), norm(" ".join(w["w"] for w in ws))).ratio()\n    return ws, sim\n\nreport = {}\napi = HfApi(token=tok)\napi.create_repo(REPO, repo_type="model", private=True, exist_ok=True)\nhave = set(api.list_repo_files(REPO, repo_type="model"))\nfor sh in SHOTS:\n    k = sh["key"]\n    if f"{PREFIX}/shots/{k}.wav" in have and f"{PREFIX}/words/{k}.json" in have:\n        jw = json.loads(Path(hf_hub_download(REPO, f"{PREFIX}/words/{k}.json", token=tok)).read_text())\n        wv, wsr = sf.read(hf_hub_download(REPO, f"{PREFIX}/shots/{k}.wav", token=tok))\n        sf.write(out / "shots" / f"{k}.wav", wv, wsr); (out / "words" / f"{k}.json").write_text(json.dumps(jw, indent=1))\n        report[k] = {"seed": jw["seed"], "sim": round(jw["sim"], 3), "dur": round(len(wv) / wsr, 2)}\n        print(f"{k} resumed from HF", flush=True); continue\n    best = None\n    for seed in (11, 23, 37):\n        t0 = time.time()\n        wav, sr = synth(sh["text"], seed)\n        ws, sim = transcribe(wav, sr, sh["text"])\n        dur = len(wav) / sr; wps = len(sh["text"].split()) / max(dur, 0.1)\n        print(f"{sh[\'key\']} seed={seed} sim={sim:.3f} dur={dur:.1f}s wps={wps:.2f} ({time.time()-t0:.0f}s)", flush=True)\n        score = sim - (0.2 if wps < 1.6 or wps > 3.4 else 0)\n        if best is None or score > best[0]: best = (score, sim, seed, wav, sr, ws)\n        if sim >= 0.9 and 1.6 <= wps <= 3.4: break\n    _, sim, seed, wav, sr, ws = best\n    sf.write(out / "shots" / f"{sh[\'key\']}.wav", wav, sr)\n    (out / "words" / f"{sh[\'key\']}.json").write_text(json.dumps({"seed": seed, "sim": sim, "sr": sr, "words": ws}, indent=1))\n    report[sh["key"]] = {"seed": seed, "sim": round(sim, 3), "dur": round(len(wav) / sr, 2)}\n    for sub, ext in (("shots", "wav"), ("words", "json")):\n        try: api.upload_file(path_or_fileobj=str(out / sub / f"{k}.{ext}"), path_in_repo=f"{PREFIX}/{sub}/{k}.{ext}", repo_id=REPO, repo_type="model")\n        except Exception as e: print("partial upload failed", k, e, flush=True)\n\n(out / "report.json").write_text(json.dumps(report, indent=1))\nprint(json.dumps(report, indent=1), flush=True)\napi.upload_folder(folder_path=str(out), repo_id=REPO, repo_type="model", path_in_repo=PREFIX)\nprint("UPLOADED", REPO, PREFIX, flush=True)\n', "tts", "exec"))
