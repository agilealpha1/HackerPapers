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
