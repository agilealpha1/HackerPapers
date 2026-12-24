# Our own test of Zhang et al. 2017 ("Understanding deep learning requires rethinking generalization"), Sec. 2.1 / Fig. 1 / Table 1.
# The paper's small AlexNet for CIFAR-10 (Appendix A): two (conv 5x5 -> max-pool 3x3 -> LRN) modules, FC 384, FC 192, 10-way linear.
# Input: centre crop 28x28, per-image whitening. SGD momentum 0.9, lr 0.01, x0.95 per epoch, no weight decay, no augmentation.
# Runs: label corruption p in {0, 0.2, 0.4, 0.6, 0.8, 1.0} (each label replaced with prob. p by a uniform random class, fixed for all epochs),
# plus "gaussian": every image replaced by Gaussian noise with the dataset's mean and std (true labels kept).
# A run stops when full-pass train accuracy >= 99.5% or at the epoch/time budget. Each run uploads to HF as soon as it ends (resumable).
import os, json, time, pathlib, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from huggingface_hub import HfApi, hf_hub_download
tok_hf = os.environ["HF_TOKEN"]; api = HfApi(token=tok_hf); REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"; PFX = "generalization/exp"
OUT = pathlib.Path("/content/out"); OUT.mkdir(exist_ok=True); dev = "cuda"
print("gpu", torch.cuda.get_device_name(0), flush=True)
tr = torchvision.datasets.CIFAR10("/content/data", train=True, download=True); te = torchvision.datasets.CIFAR10("/content/data", train=False, download=True)
def prep(x):  # uint8 N,32,32,3 -> centre crop 28, per-image whitening (tf.image.per_image_standardization)
    x = torch.tensor(x[:, 2:30, 2:30, :], dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    m = x.mean(dim=(1, 2, 3), keepdim=True); s = torch.maximum(x.std(dim=(1, 2, 3), keepdim=True), torch.tensor(1 / np.sqrt(28 * 28 * 3)))
    return (x - m) / s
Xtr, Xte = prep(tr.data).to(dev), prep(te.data).to(dev); Ytr0, Yte = torch.tensor(tr.targets).to(dev), torch.tensor(te.targets).to(dev)
# a few raw images for the video (12 training images, their true label and the random label they get at p = 1)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv2d(3, 64, 5, padding=2); s.c2 = nn.Conv2d(64, 64, 5, padding=2); s.f1 = nn.Linear(64 * 7 * 7, 384); s.f2 = nn.Linear(384, 192); s.f3 = nn.Linear(192, 10)
        s.lrn = nn.LocalResponseNorm(4, alpha=0.001 / 9.0, beta=0.75, k=1.0)
    def forward(s, x):
        x = s.lrn(F.max_pool2d(F.relu(s.c1(x)), 3, 2, 1)); x = s.lrn(F.max_pool2d(F.relu(s.c2(x)), 3, 2, 1))
        return s.f3(F.relu(s.f2(F.relu(s.f1(x.flatten(1))))))
def acc(net, X, Y):
    net.eval(); c = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(X), 2000): c += (net(X[i:i + 2000]).argmax(1) == Y[i:i + 2000]).sum().item()
    net.train(); return c / len(X)
def done(name):
    try: return json.loads(pathlib.Path(hf_hub_download(REPO, f"{PFX}/{name}.json", token=tok_hf, force_download=True)).read_text())
    except Exception as e: print("not yet", name, type(e).__name__, flush=True); return None
RUNS = [("p0.0", 0.0, False), ("p1.0", 1.0, False), ("p0.4", 0.4, False), ("p0.8", 0.8, False), ("p0.2", 0.2, False), ("p0.6", 0.6, False), ("gaussian", 0.0, True)]
MAXEP, BUDGET = 220, 22 * 60
summary = {}
for name, p, gauss in RUNS:
    r = done(name)
    if r: summary[name] = {k: r[k] for k in ("epochs", "train_acc", "test_acc", "seconds")}; continue
    g = torch.Generator(device="cpu").manual_seed(1234)
    Y = Ytr0.clone(); flip = torch.rand(len(Y), generator=g) < p; Y[flip.to(dev)] = torch.randint(0, 10, (int(flip.sum()),), generator=g).to(dev)
    X = Xtr
    if gauss:
        X = (torch.randn(Xtr.shape, generator=g) * Xtr.std().item() + Xtr.mean().item()).to(dev); Xt = (torch.randn(Xte.shape, generator=g) * Xte.std().item() + Xte.mean().item()).to(dev)
    torch.manual_seed(0); net = Net().to(dev); n_par = sum(q.numel() for q in net.parameters())
    opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9); sch = torch.optim.lr_scheduler.ExponentialLR(opt, 0.95); scaler = torch.amp.GradScaler()
    curve, t0, ep = [], time.time(), 0
    for ep in range(1, MAXEP + 1):
        perm = torch.randperm(len(X), device=dev); tot = 0.
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            with torch.autocast("cuda", dtype=torch.float16): loss = F.cross_entropy(net(X[b]), Y[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(b)
        sch.step(); ta = acc(net, X, Y); va = acc(net, Xt if gauss else Xte, Yte)
        curve.append(dict(epoch=ep, loss=round(tot / len(X), 4), train_acc=round(ta, 4), test_acc=round(va, 4), sec=round(time.time() - t0, 1)))
        if ep % 5 == 0 or ta >= .995: print(name, "epoch", ep, "loss", round(tot / len(X), 3), "train", round(ta, 4), "test", round(va, 4), f"{time.time() - t0:.0f}s", flush=True)
        if ta >= .995 or time.time() - t0 > BUDGET: break
    res = dict(run=name, corruption=p, gaussian=gauss, params=n_par, epochs=ep, train_acc=curve[-1]["train_acc"], test_acc=curve[-1]["test_acc"], seconds=round(time.time() - t0, 1),
               labels_changed=int((Y != Ytr0).sum().item()), stop="train>=99.5%" if curve[-1]["train_acc"] >= .995 else "budget", gpu=torch.cuda.get_device_name(0), curve=curve,
               setup="small AlexNet (paper App. A), 28x28 centre crop, per-image whitening, SGD m0.9 lr0.01 x0.95/epoch, batch 128, fp16 autocast, no wd/aug")
    if name == "p1.0": res["examples"] = dict(images=tr.data[:12].tolist(), true=[int(v) for v in Ytr0[:12]], random=[int(v) for v in Y[:12]], classes=tr.classes)
    pth = OUT / f"{name}.json"; pth.write_text(json.dumps(res)); api.upload_file(path_or_fileobj=str(pth), path_in_repo=f"{PFX}/{name}.json", repo_id=REPO, repo_type="model")
    print("RESULT", name, "params", n_par, "epochs", ep, "train", res["train_acc"], "test", res["test_acc"], flush=True)
    summary[name] = {k: res[k] for k in ("epochs", "train_acc", "test_acc", "seconds")}
(OUT / "summary.json").write_text(json.dumps(summary)); api.upload_file(path_or_fileobj=str(OUT / "summary.json"), path_in_repo=f"{PFX}/summary.json", repo_id=REPO, repo_type="model")
print("UPLOADED", json.dumps(summary), flush=True)
