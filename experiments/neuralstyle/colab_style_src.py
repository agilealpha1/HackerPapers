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
