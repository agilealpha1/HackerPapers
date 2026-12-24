"""Our own copy-task test of the Neural Turing Machine (Graves et al. 2014), run on Colab.

NTM: LSTM controller (100 units), memory 128 x 20, one read head and one write head, shifts -1/0/+1.
LSTM baseline: 3 stacked layers of 256 units (the paper's Table 3 size).
Task (paper Sec. 4.1): random 8-bit vectors, length 1..20, then a delimiter; the network must then output
the sequence with no further input. Loss = cross-entropy on the output phase, reported in bits per sequence.
Test: lengths 10, 20, 30, 50, 80, 100, 120 (never seen in training beyond 20).
Every phase checkpoints to the Hugging Face repo every 10 minutes and resumes after a lost session.
Writes ntm/exp/ntm.json and prints UPLOADED.
"""
import os, json, time, math, pathlib, io
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download

tok = os.environ["HF_TOKEN"]; api = HfApi(token=tok); REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"; PFX = "ntm/exp"
dev = "cuda"; OUT = pathlib.Path("/content/ntm"); OUT.mkdir(exist_ok=True)
print("gpu", torch.cuda.get_device_name(0), flush=True)
W, N, Mw, B = 8, 128, 20, 32          # bits, memory locations, memory width, batch
NTM_MIN, LSTM_MIN = 55, 35            # wall-clock training budget per run (minutes)

def batch(L, b=B, g=None):
    x = torch.zeros(2 * L + 1, b, W + 1); seq = (torch.rand(L, b, W, generator=g) < .5).float()
    x[:L, :, :W] = seq; x[L, :, W] = 1
    return x.to(dev), seq.to(dev)

class NTM(nn.Module):
    def __init__(s, H=100):
        super().__init__(); s.H = H
        s.ctrl = nn.LSTMCell(W + 1 + Mw, H)
        s.rh = nn.Linear(H, Mw + 6); s.wh = nn.Linear(H, Mw + 6 + 2 * Mw); s.out = nn.Linear(H + Mw, W)
        s.r0 = nn.Parameter(torch.randn(Mw) * .01); s.h0 = nn.Parameter(torch.zeros(H)); s.c0 = nn.Parameter(torch.zeros(H))
    def address(s, p, M, wp):
        k, beta, g, sh, gam = p[:, :Mw], F.softplus(p[:, Mw]), torch.sigmoid(p[:, Mw + 1]), F.softmax(p[:, Mw + 2:Mw + 5], -1), 1 + F.softplus(p[:, Mw + 5])
        cos = (M @ k.unsqueeze(-1)).squeeze(-1) / (M.norm(dim=-1) * k.norm(dim=-1, keepdim=True) + 1e-8)
        wc = F.softmax(beta.unsqueeze(-1) * cos, -1)                                   # eq. 5-6
        wg = g.unsqueeze(-1) * wc + (1 - g.unsqueeze(-1)) * wp                         # eq. 7
        ws = sh[:, 0:1] * torch.roll(wg, -1, 1) + sh[:, 1:2] * wg + sh[:, 2:3] * torch.roll(wg, 1, 1)   # eq. 8, shifts -1/0/+1
        wpow = (ws + 1e-12) ** gam.unsqueeze(-1); return wpow / wpow.sum(-1, keepdim=True)  # eq. 9
    def forward(s, x, trace=False):
        T, b, _ = x.shape
        M = torch.full((b, N, Mw), 1e-6, device=x.device)
        w0 = torch.zeros(b, N, device=x.device); w0[:, 0] = 1; wr, ww = w0, w0.clone()
        r = s.r0.expand(b, Mw); h, c = s.h0.expand(b, s.H), s.c0.expand(b, s.H); ys, tr = [], []
        for t in range(T):
            h, c = s.ctrl(torch.cat([x[t], r], -1), (h, c))
            pw = s.wh(h); ww = s.address(pw[:, :Mw + 6], M, ww)
            e, a = torch.sigmoid(pw[:, Mw + 6:2 * Mw + 6]), torch.tanh(pw[:, 2 * Mw + 6:])
            M = M * (1 - ww.unsqueeze(-1) * e.unsqueeze(1)) + ww.unsqueeze(-1) * a.unsqueeze(1)   # eq. 3-4
            wr = s.address(s.rh(h), M, wr); r = (wr.unsqueeze(-1) * M).sum(1)                     # eq. 2
            ys.append(s.out(torch.cat([h, r], -1)))
            if trace: tr.append((ww[0].detach().cpu(), wr[0].detach().cpu(), a[0].detach().cpu(), r[0].detach().cpu()))
        return (torch.stack(ys), tr) if trace else torch.stack(ys)

class LSTMNet(nn.Module):
    def __init__(s): super().__init__(); s.l = nn.LSTM(W + 1, 256, 3); s.out = nn.Linear(256, W)
    def forward(s, x): return s.out(s.l(x)[0])

def cost_bits(logits, seq, L):     # cross-entropy over the output phase, bits per sequence
    return F.binary_cross_entropy_with_logits(logits[L + 1:], seq, reduction="sum") / seq.shape[1] / math.log(2)

def nparams(m): return sum(p.numel() for p in m.parameters())

def load(name):
    try: return torch.load(hf_hub_download(REPO, f"{PFX}/{name}.pt", token=tok, force_download=True), map_location=dev, weights_only=False)
    except Exception as e: print("no checkpoint", name, type(e).__name__, flush=True); return None

def save(name, st):
    p = OUT / f"{name}.pt"; torch.save(st, p); api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{PFX}/{name}.pt", repo_id=REPO, repo_type="model")
    print("checkpoint", name, st["step"], flush=True)

def train(name, model, minutes, lr, seed):
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=lr)
    st = load(name); curve, step, used, done = [], 0, 0.0, False
    if st: model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); curve, step, used, done = st["curve"], st["step"], st["used"], st["done"]
    if done: print(name, "already trained", step, flush=True); return curve, step, used
    t0, last, acc, k = time.time() - used, time.time(), 0.0, 0
    while True:
        L = int(torch.randint(1, 21, (1,))); x, seq = batch(L)
        loss = cost_bits(model(x), seq, L); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), 10); opt.step()
        step += 1; acc += loss.item(); k += 1
        if not math.isfinite(loss.item()): print(name, "non-finite loss at", step, flush=True); break
        if step % 200 == 0:
            curve.append([step * B, round(acc / k, 4)]); acc, k = 0.0, 0
            if step % 2000 == 0: print(name, step * B, "sequences", curve[-1][1], "bits", round((time.time() - t0) / 60, 1), "min", flush=True)
            el = time.time() - t0
            stop = el > minutes * 60 or (len(curve) >= 5 and max(c[1] for c in curve[-5:]) < 0.02)
            if stop or time.time() - last > 600:
                save(name, dict(model=model.state_dict(), opt=opt.state_dict(), curve=curve, step=step, used=el, done=stop)); last = time.time()
            if stop: break
    return curve, step, time.time() - t0

@torch.no_grad()
def evaluate(model, lengths=(10, 20, 30, 50, 80, 100, 120), n=200):
    g = torch.Generator().manual_seed(1234); res = {}
    for L in lengths:
        errs, cost = [], 0.0
        for _ in range(n // 50):
            x, seq = batch(L, 50, g); y = model(x)
            cost += cost_bits(y, seq, L).item() * 50
            errs += ((y[L + 1:] > 0).float() != seq).sum((0, 2)).tolist()
        res[L] = dict(bit_errors=round(sum(errs) / len(errs), 3), perfect=round(sum(e == 0 for e in errs) / len(errs), 3), cost_bits=round(cost / n, 3))
    return res

@torch.no_grad()
def examples(model, ntm):
    g = torch.Generator().manual_seed(77); ex = {}
    for L in (10, 20, 50, 120):
        x, seq = batch(L, 1, g); y = model(x)
        p = torch.sigmoid(y[L + 1:, 0]).cpu()
        ex[L] = dict(target=seq[:, 0].int().cpu().tolist(), out=[[round(v, 3) for v in row] for row in p.tolist()])
    return ex

res = dict(started_utc=time.strftime("%Y-%m-%d %H:%M"), gpu=torch.cuda.get_device_name(0), batch=B, memory=[N, Mw], train_lengths=[1, 20], runs={})
best = None
for seed in (1, 2):
    m = NTM().to(dev); name = f"ntm_seed{seed}"
    curve, steps, sec = train(name, m, NTM_MIN, 1e-3, seed)
    ev = evaluate(m); res["runs"][name] = dict(params=nparams(m), curve=curve, sequences=steps * B, minutes=round(sec / 60, 1), eval=ev)
    print(name, {L: v["bit_errors"] for L, v in ev.items()}, flush=True)
    if best is None or ev[20]["bit_errors"] < res["runs"][best[0]]["eval"][20]["bit_errors"]: best = (name, m)
    if ev[20]["bit_errors"] < 0.05: break
res["ntm_best"] = best[0]
lm = LSTMNet().to(dev); curve, steps, sec = train("lstm", lm, LSTM_MIN, 1e-3, 1)
res["runs"]["lstm"] = dict(params=nparams(lm), curve=curve, sequences=steps * B, minutes=round(sec / 60, 1), eval=evaluate(lm))
print("lstm", {L: v["bit_errors"] for L, v in res["runs"]["lstm"]["eval"].items()}, flush=True)

# example outputs (Fig. 4/5 style) and the NTM memory trace on one length-20 sequence (Fig. 6 style)
m = best[1]; res["examples"] = dict(ntm=examples(m, True), lstm=examples(lm, False))
g = torch.Generator().manual_seed(5); x, seq = batch(20, 1, g)
with torch.no_grad(): y, tr = m(x, trace=True)
r3 = lambda t: [round(v, 3) for v in t.tolist()]
res["trace"] = dict(L=20, input=x[:, 0].int().cpu().tolist(), out=[r3(v) for v in torch.sigmoid(y[:, 0]).cpu()],
                    write_w=[r3(a) for a, _, _, _ in tr], read_w=[r3(b) for _, b, _, _ in tr], add=[r3(c) for _, _, c, _ in tr], read=[r3(d) for _, _, _, d in tr])
(OUT / "ntm.json").write_text(json.dumps(res))
api.upload_file(path_or_fileobj=str(OUT / "ntm.json"), path_in_repo=f"{PFX}/ntm.json", repo_id=REPO, repo_type="model")
print("UPLOADED", flush=True)
