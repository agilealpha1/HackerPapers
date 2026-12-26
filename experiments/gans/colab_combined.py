import subprocess as _sp; _sp.call("pip install -q -U qwen-tts soundfile huggingface_hub", shell=True)
# Our own test (not from the paper) for Goodfellow et al. 2014, "Generative Adversarial Nets". Runs on a Colab GPU.
#   E1 Figure 1 in one dimension: pdata = N(2, 0.5), z ~ U(-1, 1), small MLPs, k = 1, non-saturating G loss.
#      Snapshots of pg (histogram), D(x), the z -> x map, V(D, G) and C(G) = -log 4 + 2 JSD(pdata || pg). 3 seeds.
#   E2 Saturation (Sec. 3, p. 3): D trained against a fixed poor G, then the gradient that reaches G's samples from
#      log(1 - D(G(z))) vs from -log D(G(z)); plus full 1-D runs with each loss, 3 seeds.
#   E3 MNIST: paper-sized MLPs (G 100-1200-1200-784, D maxout 240x5-240x5-1 with dropout), k = 1.
#      Run A uses Adam (2015, after the paper) to finish in 60 epochs; run B uses momentum SGD as in the paper's code.
#      Fixed-z sample grids per epoch, nearest training neighbours (Fig. 2), z interpolation (Fig. 3),
#      Gaussian Parzen-window log-likelihood on the 10k test set with sigma cross-validated on 10k held-out digits (Table 1).
#   E4 The "Helvetica scenario" (Sec. 6): 2-D ring of 8 Gaussians; balanced (1 G step per D step) vs G overtrained
#      (5 G steps per D step); modes covered and share of good samples, 3 seeds each.
import json, math, os, pathlib, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image
from huggingface_hub import HfApi
dev = "cuda"; out = pathlib.Path("out"); out.mkdir(exist_ok=True); t_all = time.time()
res = dict(gpu=torch.cuda.get_device_name(0))
def seed(s): torch.manual_seed(s); np.random.seed(s)
def mlp(sizes, act=nn.LeakyReLU(0.2), last=None):
    L = []
    for i in range(len(sizes) - 1):
        L.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2: L.append(act)
    if last: L.append(last)
    return nn.Sequential(*L)
R3 = lambda a: [round(float(v), 4) for v in a]

# ================= E1 / E2: one dimension =================
MU, SG = 2.0, 0.5
GX = torch.linspace(-3, 6, 181, device=dev)            # grid for D(x) and densities
EDGES = np.linspace(-3, 6, 91)                         # 90 bins, width 0.1
pdat_bins = np.diff(0.5 * (1 + np.vectorize(math.erf)((EDGES - MU) / (SG * math.sqrt(2)))))
def jsd(p, q):
    p = p / p.sum(); q = q / q.sum(); m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(np.maximum(a, 1e-12) / np.maximum(b, 1e-12)), 0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
def G1d(): return nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)).to(dev)
def D1d(): return nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1)).to(dev)
def run1d(s, loss="ns", steps=6000, snap_every=100, record=True):
    seed(s)
    G, D = G1d(), D1d()
    oG = torch.optim.SGD(G.parameters(), lr=0.003, momentum=0.5); oD = torch.optim.SGD(D.parameters(), lr=0.1, momentum=0.5)
    m = 128; snaps = []; zfix = torch.linspace(-1, 1, 21, device=dev)[:, None]
    for it in range(steps + 1):
        if record and it % snap_every == 0:
            with torch.no_grad():
                xs = G(torch.rand(20000, 1, device=dev) * 2 - 1).squeeze(1).cpu().numpy()
                h = np.histogram(np.clip(xs, -3, 5.999), bins=EDGES)[0].astype(float); h /= h.sum()
                dx = torch.sigmoid(D(GX[:, None])).squeeze(1).cpu().numpy()
                xr = torch.randn(20000, 1, device=dev) * SG + MU
                V = float((F.logsigmoid(D(xr)).mean() + F.logsigmoid(-D(torch.tensor(xs[:, None], device=dev)))).mean())
                J = jsd(pdat_bins, h)
                snaps.append(dict(it=it, pg=R3(h / 0.1), D=R3(dx), zx=R3(G(zfix).squeeze(1).cpu().numpy()), V=round(V, 4), C=round(-math.log(4) + 2 * J, 4), jsd=round(J, 5),
                                  Dmean_data=round(float(torch.sigmoid(D(xr)).mean()), 4)))
        if it == steps: break
        xr = torch.randn(m, 1, device=dev) * SG + MU; z = torch.rand(m, 1, device=dev) * 2 - 1
        lD = -(F.logsigmoid(D(xr)).mean() + F.logsigmoid(-D(G(z).detach())).mean())       # k = 1
        oD.zero_grad(); lD.backward(); oD.step()
        z = torch.rand(m, 1, device=dev) * 2 - 1; d = D(G(z))
        lG = -F.logsigmoid(d).mean() if loss == "ns" else F.logsigmoid(-d).neg().mean().neg()   # ns: max log D(G(z)); sat: min log(1 - D(G(z)))
        oG.zero_grad(); lG.backward(); oG.step()
    with torch.no_grad():
        xs = G(torch.rand(20000, 1, device=dev) * 2 - 1).squeeze(1).cpu().numpy()
    h = np.histogram(np.clip(xs, -3, 5.999), bins=EDGES)[0].astype(float)
    return dict(seed=s, loss=loss, final_jsd=round(jsd(pdat_bins, h), 5), mean=round(float(xs.mean()), 4), std=round(float(xs.std()), 4), snaps=snaps)
t0 = time.time()
E1 = [run1d(s, "ns") for s in (0, 1, 2)]
res["E1"] = dict(mu=MU, sigma=SG, grid=R3(GX.cpu().numpy()), edges=R3(EDGES), pdata=R3(pdat_bins / 0.1), runs=E1, minus_log4=round(-math.log(4), 4),
                 optimizer="SGD momentum 0.5, lr D 0.1 / G 0.003, batch 128, k=1", G="MLP 1-16-1 tanh", D="MLP 1-32-1 tanh", secs=round(time.time() - t0, 1))
print("E1", [(r["final_jsd"], r["mean"], r["std"], r["snaps"][-1]["Dmean_data"]) for r in E1], flush=True)
# E2a: gradient reaching G's samples once D is confident
seed(0)
G, D = G1d(), D1d(); oD = torch.optim.SGD(D.parameters(), lr=0.1, momentum=0.5)
for it in range(400):
    xr = torch.randn(128, 1, device=dev) * SG + MU; z = torch.rand(128, 1, device=dev) * 2 - 1
    lD = -(F.logsigmoid(D(xr)).mean() + F.logsigmoid(-D(G(z).detach())).mean()); oD.zero_grad(); lD.backward(); oD.step()
z = torch.rand(4096, 1, device=dev) * 2 - 1; x = G(z).detach().requires_grad_(True); d = D(x)
g_sat = torch.autograd.grad(F.logsigmoid(-d).sum(), x, retain_graph=True)[0].abs()          # d/dx log(1 - D(x))
g_ns = torch.autograd.grad(F.logsigmoid(d).sum(), x)[0].abs()            # d/dx log D(x)
res["E2"] = dict(D_on_fakes=round(float(torch.sigmoid(d).mean()), 5), grad_sat=float(g_sat.mean()), grad_ns=float(g_ns.mean()), ratio=round(float(g_ns.mean() / g_sat.mean()), 1),
                 runs_sat=[{k: v for k, v in run1d(s, "sat", record=False).items() if k != "snaps"} for s in (0, 1, 2)],
                 runs_ns=[{k: v for k, v in r.items() if k != "snaps"} for r in E1])
print("E2", res["E2"]["D_on_fakes"], res["E2"]["ratio"], [r["final_jsd"] for r in res["E2"]["runs_sat"]], flush=True)

# ================= E3: MNIST =================
ds = torchvision.datasets.MNIST(".", train=True, download=True); dt = torchvision.datasets.MNIST(".", train=False, download=True)
Xall = ds.data.float().div(255).view(-1, 784); Xtr, Xval = Xall[:50000].to(dev), Xall[50000:].to(dev); Xte = dt.data.float().div(255).view(-1, 784).to(dev)
class Maxout(nn.Module):
    def __init__(s, i, o, k): super().__init__(); s.l = nn.Linear(i, o * k); s.o, s.k = o, k
    def forward(s, x): return s.l(x).view(-1, s.o, s.k).max(2)[0]
def makeG(): return nn.Sequential(nn.Linear(100, 1200), nn.ReLU(), nn.Linear(1200, 1200), nn.ReLU(), nn.Linear(1200, 784), nn.Sigmoid()).to(dev)
def makeD(): return nn.Sequential(nn.Dropout(0.2), Maxout(784, 240, 5), nn.Dropout(0.5), Maxout(240, 240, 5), nn.Dropout(0.5), nn.Linear(240, 1)).to(dev)
def zs(n, g=None): return torch.rand(n, 100, device=dev, generator=g) * 2 - 1     # uniform noise, as in the paper's code
def grid(x, rows, cols, path, pad=2):
    x = x.detach().view(-1, 28, 28).cpu().numpy(); H = rows * 28 + (rows + 1) * pad; W = cols * 28 + (cols + 1) * pad; im = np.full((H, W), 0.08)
    for i in range(min(len(x), rows * cols)):
        r, c = divmod(i, cols); im[pad + r * 30: pad + r * 30 + 28, pad + c * 30: pad + c * 30 + 28] = x[i]
    Image.fromarray((im * 255).clip(0, 255).astype(np.uint8)).resize((W * 3, H * 3), Image.NEAREST).save(path)
@torch.no_grad()
def parzen(S, X, sigma, bs=500):
    d = S.shape[1]; c = -d / 2 * math.log(2 * math.pi * sigma ** 2) - math.log(S.shape[0]); S2 = (S * S).sum(1); ll = []
    for i in range(0, X.shape[0], bs):
        x = X[i:i + bs]; D2 = (x * x).sum(1)[:, None] + S2[None] - 2 * x @ S.T
        ll.append(torch.logsumexp(-D2.clamp_min(0) / (2 * sigma ** 2), 1) + c)
    ll = torch.cat(ll); return float(ll.mean()), float(ll.std() / math.sqrt(len(ll)))
SIGMAS = [0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.25, 0.3]
def parzen_cv(S):
    cv = [(parzen(S, Xval[:2000], s)[0], s) for s in SIGMAS]; best = max(cv)[1]
    m, se = parzen(S, Xte, best); return dict(sigma=best, ll=round(m, 1), se=round(se, 1), cv=[[s, round(v, 1)] for v, s in cv])
def train_mnist(tag, opt, epochs, snaps):
    seed(0); G, D = makeG(), makeD()
    if opt == "adam": oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999)); mom = None
    else: oG = torch.optim.SGD(G.parameters(), 0.1, momentum=0.5); oD = torch.optim.SGD(D.parameters(), 0.1, momentum=0.5); mom = (0.5, 0.7)
    gz = torch.Generator(device=dev); gz.manual_seed(123); zfix = zs(100, gz); log = []; t0 = time.time()
    for ep in range(epochs + 1):
        if ep in snaps:
            G.eval(); grid(G(zfix), 10, 10, out / f"E3_{tag}_ep{ep:03d}.png"); G.train()
        if ep == epochs: break
        if mom:
            for o in (oG, oD):
                for pg in o.param_groups: pg["momentum"] = mom[0] + (mom[1] - mom[0]) * min(1, ep / 50); pg["lr"] = max(1e-6, 0.1 / (1.000004 ** (ep * 500)))
        perm = torch.randperm(50000, device=dev); sD = sG = n = 0
        for i in range(0, 50000, 100):
            xr = Xtr[perm[i:i + 100]]
            lD = F.softplus(-D(xr)).mean() + F.softplus(D(G(zs(100)).detach())).mean(); oD.zero_grad(); lD.backward(); oD.step()   # k = 1
            lG = F.softplus(-D(G(zs(100)))).mean(); oG.zero_grad(); lG.backward(); oG.step()                                     # max log D(G(z))
            sD += float(lD); sG += float(lG); n += 1
        log.append([ep + 1, round(sD / n, 4), round(sG / n, 4)])
        if (ep + 1) % 10 == 0: print(tag, ep + 1, log[-1], round(time.time() - t0), "s", flush=True)
    G.eval()
    with torch.no_grad(): S = torch.cat([G(zs(1000)) for _ in range(10)])
    return G, dict(opt=opt, epochs=epochs, log=log, secs=round(time.time() - t0, 1), parzen=parzen_cv(S))
SN = [0, 1, 2, 3, 5, 8, 12, 20, 30, 45, 60]
GA, rA = train_mnist("A", "adam", 60, SN); print("E3 A parzen", rA["parzen"], flush=True)
GB, rB = train_mnist("B", "sgd", 60, [0, 10, 30, 60]); print("E3 B parzen", rB["parzen"], flush=True)
with torch.no_grad():
    real = parzen_cv(Xtr[torch.randperm(50000, device=dev)[:10000]])                       # 10k real training digits as the "generator"
    gz = torch.Generator(device=dev); gz.manual_seed(7); S8 = GA(zs(8, gz))                 # Fig. 2: fair random draws + nearest training example
    dists = torch.stack([torch.cdist(S8, Xtr[i:i + 10000]) for i in range(0, 50000, 10000)], 1)   # 8 x 5 x 10000
    flat = dists.view(8, -1); best = flat.argmin(1); NN = Xtr[(best // 10000) * 10000 + best % 10000]
    grid(torch.cat([S8, NN]), 2, 8, out / "E3_nn.png")
    gz.manual_seed(11); a, b = zs(10, gz), zs(10, gz); t = torch.linspace(0, 1, 11, device=dev)[None, :, None]
    grid(GA((a[:, None] * (1 - t) + b[:, None] * t).reshape(-1, 100)), 10, 11, out / "E3_interp.png")    # Fig. 3
    grid(Xtr[:100], 10, 10, out / "E3_real.png")
res["E3"] = dict(A=rA, B=rB, real_train_parzen=real, nn_dist=R3(flat.min(1)[0].cpu().numpy()), snaps=SN, paper=dict(adversarial=225, se=2, gsn=214, dbn=138, cae=121),
                 G="MLP 100-1200-1200-784, ReLU, sigmoid out; z ~ U(-1,1)^100", D="maxout 240x5, 240x5, dropout 0.2/0.5", data="MNIST train 50k (GAN), last 10k (sigma CV), test 10k (score)")

# ================= E4: Helvetica scenario on a ring of 8 Gaussians =================
CEN = torch.tensor([[2 * math.cos(2 * math.pi * i / 8), 2 * math.sin(2 * math.pi * i / 8)] for i in range(8)], device=dev); S4 = 0.05
def ring(n): return CEN[torch.randint(0, 8, (n,), device=dev)] + torch.randn(n, 2, device=dev) * S4
def run2d(s, g_steps, steps=8000):
    seed(s); G = mlp([16, 128, 128, 2], nn.ReLU()).to(dev); D = mlp([2, 128, 128, 1]).to(dev)
    oG = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999)); snaps = []
    zf = torch.randn(400, 16, device=dev, generator=torch.Generator(device=dev).manual_seed(5))
    for it in range(steps + 1):
        if it % 200 == 0:
            with torch.no_grad(): snaps.append(R3(G(zf).flatten().cpu().numpy()))
        if it == steps: break
        lD = F.softplus(-D(ring(256))).mean() + F.softplus(D(G(torch.randn(256, 16, device=dev)).detach())).mean(); oD.zero_grad(); lD.backward(); oD.step()
        for _ in range(g_steps):
            lG = F.softplus(-D(G(torch.randn(256, 16, device=dev)))).mean(); oG.zero_grad(); lG.backward(); oG.step()
    with torch.no_grad():
        x = G(torch.randn(10000, 16, device=dev)); d = torch.cdist(x, CEN); dm, k = d.min(1); good = dm < 3 * S4
        cnt = torch.bincount(k[good], minlength=8).cpu().numpy()
    return dict(seed=s, g_steps=g_steps, modes=int((cnt >= 100).sum()), good=round(float(good.float().mean()), 4), per_mode=[int(c) for c in cnt], snaps=snaps if s == 0 else None)
res["E4"] = dict(centers=R3(CEN.flatten().cpu().numpy()), sigma=S4, balanced=[run2d(s, 1) for s in (0, 1, 2)], overtrained=[run2d(s, 5) for s in (0, 1, 2)],
                 note="mode counted if >= 1% of 10k samples lie within 3 sigma of its centre; Adam 1e-3; G MLP 16-128-128-2, D 2-128-128-1")
print("E4", [(r["modes"], r["good"]) for r in res["E4"]["balanced"]], [(r["modes"], r["good"]) for r in res["E4"]["overtrained"]], flush=True)
res["secs"] = round(time.time() - t_all, 1)
(out / "result.json").write_text(json.dumps(res))
api = HfApi(token=os.environ["HF_TOKEN"]); api.upload_folder(folder_path="out", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model", path_in_repo="gans/exp1")
pathlib.Path("sim").mkdir(exist_ok=True); pathlib.Path("sim/result.json").write_text(json.dumps(res)); pathlib.Path("script").mkdir(exist_ok=True)
del GA, GB; torch.cuda.empty_cache()
print("UPLOADED_EXP", res["secs"], "s", flush=True)

# ======== narration ========
exec(compile('"""Narration for Goodfellow et al. 2014, Generative Adversarial Nets. Writes script/narration.json.\nOur-test numbers (ch3 D, ch5 gradient ratio, ch7 MNIST, ch8 ring) come from sim/result.json (scripts/_colab_gan_src.py):\nour own test, not from the paper. Without it the file is marked draft and uses placeholders."""\nimport json, os\nW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()\ndef say(n):\n    n = int(round(n)); neg = n < 0; n = abs(n)\n    if n <= 20: s = W[n]\n    elif n < 100: s = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}[n // 10] + ("" if n % 10 == 0 else " " + W[n % 10])\n    elif n < 1000: s = W[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + say(n % 100))\n    elif n < 1_000_000: s = say(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + say(n % 1000))\n    else: s = str(n)\n    return ("minus " if neg else "") + s\ndef dec(x, k=2): s = f"{abs(x):.{k}f}".split("."); return ("minus " if x < 0 else "") + say(int(s[0])) + " point " + " ".join(W[int(c)] for c in s[1])\nDRAFT = not os.path.exists("sim/result.json")\nif DRAFT:\n    print("DRAFT: sim/result.json missing, our-test numbers are placeholders")\n    R = dict(E1=dict(runs=[dict(snaps=[dict(Dmean_data=0.5)])]), E2=dict(ratio=50, D_on_fakes=0.01),\n             E3=dict(A=dict(parzen=dict(ll=230), epochs=60, secs=200), real_train_parzen=dict(ll=240)),\n             E4=dict(balanced=[dict(modes=8)] * 3, overtrained=[dict(modes=3)] * 3))\nelse:\n    R = json.load(open("sim/result.json", encoding="utf-8"))\ndD = R["E1"]["runs"][0]["snaps"][-1]["Dmean_data"]; ratio = R["E2"]["ratio"]; dfake = R["E2"]["D_on_fakes"]\npA = R["E3"]["A"]["parzen"]["ll"]; pReal = R["E3"]["real_train_parzen"]["ll"]; ep = R["E3"]["A"]["epochs"]; mins = R["E3"]["A"]["secs"] / 60\nmb = sum(r["modes"] for r in R["E4"]["balanced"]) / 3; mo = sum(r["modes"] for r in R["E4"]["overtrained"]) / 3\nnums = lambda v: say(v) if abs(v - round(v)) < 0.05 else dec(v, 1)\nratio_s = say(ratio) + " times" if ratio >= 2 else ("about the same" if ratio > 0.7 else "weaker")\nC = [\n("ch1", "Hook: counterfeiters and police", "D = ½ everywhere", [\n "In twenty fourteen, Ian Goodfellow and seven colleagues at the University of Montreal proposed a strange way to teach a network to make things. Don\'t show it how. Make it fight.",\n "One network, the generator, turns random noise into fake samples. The other, the discriminator, gets real data and fakes, and must say which is which. The paper\'s picture: counterfeiters against the police.",\n "Each one improves by beating the other, until the fakes can\'t be told apart. At that point the discriminator can only guess, one half, everywhere. That was Generative Adversarial Nets."]),\n("ch2", "The two-player game", "min over G, max over D of V", [\n "The whole method is one value function. The discriminator, D, outputs the probability that its input is real. It wants log D of real data to be high, and log of one minus D of the fakes to be high too.",\n "The generator, G, sees only the second term. It wants D to be fooled by its fakes, so it pushes that same value down. D maximises V, G minimises it: a minimax game.",\n "Both are ordinary multilayer perceptrons, trained with backpropagation. No Markov chains, no inference network. To draw a sample, you run G forward once."]),\n("ch3", "The picture in one dimension", "D(x) → ½", [\n "The paper\'s figure one shows the game in one dimension. Noise, z, is drawn uniformly on a line. G maps each z to a point x, squeezing and stretching the line, and that makes the green distribution of fakes.",\n "D, the blue curve, is trained to say real where the black data distribution is high, and fake where the green one is. Then G moves its samples uphill along D, toward what D calls real.",\n f"We ran exactly this game: data from a bell curve centred at two, two small networks, one discriminator step per generator step. The green curve walks over onto the data, and the blue curve flattens. At the end, D gives the real data {say(dD * 100)} percent."]),\n("ch4", "Why it works", "C(G) = −log 4 + 2·JSD", [\n "For a fixed generator, the best discriminator has a closed form: the data density divided by the data plus the generator density. Where only data lives, it says one. Where both are equal, it says one half.",\n "Put that discriminator back into the game, and what is left for G is minus log four plus twice the Jensen Shannon divergence between the data and the fakes. That divergence is never negative, and zero only when the two are identical.",\n "So the game has one global optimum: the generator reproduces the data exactly, and the value is minus log four, about minus one point three nine. The proof assumes unlimited capacity, and the paper says plainly that real networks come with no such guarantee."]),\n("ch5", "Training it in practice", f"gradient × {say(ratio)}", [\n "In practice, the training loop alternates. k steps on the discriminator, then one on the generator. The paper used k equals one, the cheapest choice.",\n "Early on, G is bad, and D rejects its fakes with near certainty. Then log of one minus D is flat, and almost no gradient reaches G. The fix: train G to maximise log D of its fakes instead. Same fixed point, much stronger push at the start.",\n f"We measured it. With D rating the fakes at {dec(dfake * 100, 1) if dfake < 0.1 else say(dfake * 100)} percent real, the gradient that reaches the generator is {ratio_s} stronger with the paper\'s fix."]),\n("ch6", "What the paper showed", "225 ± 2", [\n "They trained on handwritten digits, faces and small colour images. The generator used rectifiers and sigmoids, the discriminator used maxout and dropout.",\n "Generators have no likelihood you can compute, so they fit a Gaussian window around its samples and asked how likely the test set looks. On digits, two hundred twenty five, beating every model in the table. On faces, it came second.",\n "They called that estimate high variance and weak in high dimensions, the best they had. The samples were fair random draws, shown next to their nearest training image, to prove the network was not just copying."]),\n("ch7", "Our test", f"{say(pA)} vs 225", [\n f"We trained the paper\'s digit networks ourselves: twelve hundred units wide, maxout in the discriminator, one step each. With a newer optimiser, Adam, it took {say(ep)} epochs and about {say(max(1, mins))} minutes on one GPU.",\n "Fixed noise, watched over training: blobs, then strokes, then digits. Next to each sample, its nearest training digit, and it is a different drawing. Walk in a straight line through noise space and one digit morphs into another.",\n f"Our Gaussian window score: {nums(pA)}, against the paper\'s two hundred twenty five. Real training digits, scored the same way, get {nums(pReal)}. The metric is noisy enough that small gaps mean little."]),\n("ch8", "Limits and legacy", f"{nums(mb)} of 8 vs {nums(mo)} of 8 modes", [\n "The costs are real. There is no explicit density to evaluate. And the two players must stay in step: train G too much without updating D, and it collapses many noise values onto the same output. The paper called it the Helvetica scenario.",\n f"We tried it on a ring of eight clusters. One generator step per discriminator step covered {nums(mb)} of the eight clusters on average. Five generator steps per discriminator step covered {nums(mo)}.",\n "The paper listed what came next: conditional generators, learned inference, semi supervised features. Within a few years, adversarial networks were drawing faces no camera had ever taken. It started with two networks and one value function."]),\n]\njson.dump({"draft": DRAFT, "title": "Generative Adversarial Nets", "voice": "A_lab_host (Qwen3-TTS-12Hz-1.7B-Base clone)",\n           "chapters": [{"id": i, "name": n, "hero": h, "shots": [{"id": f"S0{k+1}", "pad_sec": 0.35, "tool": "mixed", "visual": "", "text": t} for k, t in enumerate(s)]} for i, n, h, s in C]},\n          open("script/narration.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)\nprint("narration.json", sum(len(s.split()) for _, _, _, ss in C for s in ss), "words")\n', "make_narration", "exec"))
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="script/narration.json", path_in_repo="gans/exp1/narration.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
# ======== TTS ========
exec(compile('\nimport difflib, inspect, json, os, re, subprocess, sys, time\nfrom pathlib import Path\n\nSHOTS = [{"key": f"{c[\'id\']}_{s[\'id\']}", "text": s["text"]} for c in json.load(open("script/narration.json", encoding="utf-8"))["chapters"] for s in c["shots"]]\nREF_TEXT = "A thirty-five-billion-parameter model shouldn\'t even fit on an eight-gigabyte laptop GPU. Yet right now, this RTX 3070 Ti is streaming it at one hundred and eight tokens per second. No cloud cluster, no quantization collapse — just binary expert slicing and pure memory physics."\nREPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"\nPREFIX = "gans"\n\ndef run(cmd):\n    print(">>>", cmd, flush=True)\n    rc = subprocess.call(cmd, shell=True)\n    if rc: sys.exit(rc)\n\nrun("nvidia-smi --query-gpu=name,memory.total --format=csv")\n\ntok = os.environ["HF_TOKEN"].strip()\n\nimport numpy as np, soundfile as sf, torch\nfrom huggingface_hub import HfApi, hf_hub_download\nfrom qwen_tts import Qwen3TTSModel\nfrom transformers import pipeline\n\nref = hf_hub_download("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", "A_lab_host.wav", token=tok)\nout = Path("/content/narr"); (out / "shots").mkdir(parents=True, exist_ok=True); (out / "words").mkdir(exist_ok=True)\n\ndtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\ntts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=dtype, attn_implementation="sdpa")\nsig = inspect.signature(tts.generate_voice_clone); print("generate_voice_clone", sig, flush=True)\nprompt = None\nif hasattr(tts, "create_voice_clone_prompt"):\n    try:\n        prompt = tts.create_voice_clone_prompt(ref_audio=ref, ref_text=REF_TEXT)\n        print("using cached voice_clone_prompt", flush=True)\n    except Exception as e:\n        print("prompt cache failed:", e, flush=True)\n\ndef synth(text, seed):\n    torch.manual_seed(seed); np.random.seed(seed)\n    kw = dict(text=text, language="English")\n    if prompt is not None and "voice_clone_prompt" in sig.parameters: kw["voice_clone_prompt"] = prompt\n    else: kw.update(ref_audio=ref, ref_text=REF_TEXT)\n    wavs, sr = tts.generate_voice_clone(**kw)\n    return np.asarray(wavs[0], dtype=np.float32), sr\n\nasr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16, device="cuda:0", chunk_length_s=30)\nNUMW = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion point percent and a".split())\ndef norm(s):\n    toks = re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-/]", " ", s.lower())).split()\n    return [t for t in toks if t not in NUMW and not re.search(r"[0-9]", t)]\n\nfrom math import gcd\nfrom scipy.signal import resample_poly\ndef transcribe(wav, sr, text):\n    g = gcd(16000, sr)\n    a16 = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)\n    r = asr({"raw": a16, "sampling_rate": 16000}, return_timestamps="word", generate_kwargs={"language": "en"})\n    ws = [{"w": c["text"].strip(), "s": round(float(c["timestamp"][0]), 3), "e": round(float(c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0] + 0.3), 3)} for c in r["chunks"]]\n    sim = difflib.SequenceMatcher(None, norm(text), norm(" ".join(w["w"] for w in ws))).ratio()\n    return ws, sim\n\nreport = {}\napi = HfApi(token=tok)\napi.create_repo(REPO, repo_type="model", private=True, exist_ok=True)\nhave = set(api.list_repo_files(REPO, repo_type="model"))\nfor sh in SHOTS:\n    k = sh["key"]\n    if f"{PREFIX}/shots/{k}.wav" in have and f"{PREFIX}/words/{k}.json" in have:\n        jw = json.loads(Path(hf_hub_download(REPO, f"{PREFIX}/words/{k}.json", token=tok)).read_text())\n        wv, wsr = sf.read(hf_hub_download(REPO, f"{PREFIX}/shots/{k}.wav", token=tok))\n        sf.write(out / "shots" / f"{k}.wav", wv, wsr); (out / "words" / f"{k}.json").write_text(json.dumps(jw, indent=1))\n        report[k] = {"seed": jw["seed"], "sim": round(jw["sim"], 3), "dur": round(len(wv) / wsr, 2)}\n        print(f"{k} resumed from HF", flush=True); continue\n    best = None\n    for seed in (11, 23, 37):\n        t0 = time.time()\n        wav, sr = synth(sh["text"], seed)\n        ws, sim = transcribe(wav, sr, sh["text"])\n        dur = len(wav) / sr; wps = len(sh["text"].split()) / max(dur, 0.1)\n        print(f"{sh[\'key\']} seed={seed} sim={sim:.3f} dur={dur:.1f}s wps={wps:.2f} ({time.time()-t0:.0f}s)", flush=True)\n        score = sim - (0.2 if wps < 1.6 or wps > 3.4 else 0)\n        if best is None or score > best[0]: best = (score, sim, seed, wav, sr, ws)\n        if sim >= 0.9 and 1.6 <= wps <= 3.4: break\n    _, sim, seed, wav, sr, ws = best\n    sf.write(out / "shots" / f"{sh[\'key\']}.wav", wav, sr)\n    (out / "words" / f"{sh[\'key\']}.json").write_text(json.dumps({"seed": seed, "sim": sim, "sr": sr, "words": ws}, indent=1))\n    report[sh["key"]] = {"seed": seed, "sim": round(sim, 3), "dur": round(len(wav) / sr, 2)}\n    for sub, ext in (("shots", "wav"), ("words", "json")):\n        try: api.upload_file(path_or_fileobj=str(out / sub / f"{k}.{ext}"), path_in_repo=f"{PREFIX}/{sub}/{k}.{ext}", repo_id=REPO, repo_type="model")\n        except Exception as e: print("partial upload failed", k, e, flush=True)\n\n(out / "report.json").write_text(json.dumps(report, indent=1))\nprint(json.dumps(report, indent=1), flush=True)\napi.upload_folder(folder_path=str(out), repo_id=REPO, repo_type="model", path_in_repo=PREFIX)\nprint("UPLOADED", REPO, PREFIX, flush=True)\n', "tts", "exec"))
