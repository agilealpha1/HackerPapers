"""TinyStories episode experiment (runs on a Colab GPU).
A. Two identical small GPT models (hidden 256, 4 layers, 8 heads, context 256), trained from scratch with the same
   seed, steps and token budget: one on TinyStories, one on WikiText-103. Saves sample stories, validation loss and
   fill-in test scores at fixed steps, and the top-8 next-word choices during one story (for the 3D scene).
B. Fill-in tests on released models: TinyStories-1M/3M/8M/28M/33M, GPT-2 small (124M) and GPT-2 XL (1.5B).
C. Copy check: share of the 4-token pieces in 50 sampled stories that never appear in the training text used.
Results go to sim/exp.json (uploaded to a private HF repo)."""
import json, math, os, random, subprocess, sys, time
from pathlib import Path
def run(c):
    print(">>>", c, flush=True); rc = subprocess.call(c, shell=True)
    if rc: sys.exit(rc)
run("nvidia-smi --query-gpu=name,memory.total --format=csv")
run("pip install -q -U datasets huggingface_hub")
import numpy as np, torch, torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
tok_hf = os.environ["HF_TOKEN"].strip(); dev = "cuda"; T0 = time.time()
OUT = Path("/content/exp"); OUT.mkdir(exist_ok=True); R = {"started": time.strftime("%Y-%m-%d %H:%M")}
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")  # same 50,257-token vocabulary as GPT-2
EOS = tok.eos_token_id

# ---- fill-in tests: (prompt, right answers, wrong answers); first token of each word is scored
CLOZE = [
 ("facts", "Alice was so tired when she got back home so she went straight to", ["bed"], ["school", "the"]),
 ("facts", "\"What language do they speak in France?\", Tom asked his mother. \"They speak", ["French"], ["English", "Spanish"]),
 ("facts", "If I throw a ball up in the air, eventually it will come", ["down", "back"], ["up", "true"]),
 ("facts", "It was very cold outside, so Mom told Ben to put on his warm", ["coat", "jacket", "hat", "clothes"], ["shorts", "swim"]),
 ("facts", "The ice cream sat in the hot sun for a long time. Soon it", ["melted", "started", "was"], ["froze", "grew"]),
 ("reasoning", "Lily likes cats and dogs. She asked her mom for a dog and her mom said no. So instead she asked her mom for a", ["cat", "kitten"], ["dog", "puppy"]),
 ("reasoning", "Jack told Mary, \"If you give me your banana, I'll give you my apple.\" Mary gave Jack her banana, so Jack gave Mary his", ["apple"], ["banana"]),
 ("reasoning", "Tom had a red ball and a blue kite. He gave the kite to Sue. Now Tom only had the red", ["ball"], ["kite"]),
 ("context", "Alice had both an apple and a carrot in her bag. She took the apple out of the bag and gave it to Jack. She reached into the bag again and took out the", ["carrot"], ["apple"]),
 ("context", "Ben went to visit Lily, but she was not at home. Ben knocked on the door, but no one", ["answered", "came", "opened"], ["was", "said"]),
 ("context", "Max had two dogs. One was white and the other was black. Max saw a kid with a brown dog. He told the kid, \"I see you have a brown dog. I also have", ["two"], ["a", "one"]),
 ("context", "Sara found a little bird with a hurt wing. She took the bird home and gave it some water. The next day, the", ["bird"], ["dog", "cat"]),
]
def first_ids(words): return sorted({tok(" " + w)["input_ids"][0] for w in words})
CL = [(k, p, first_ids(a), first_ids(b), a, b) for k, p, a, b in CLOZE]
@torch.no_grad()
def cloze(model):
    out = []
    for k, p, a, b, aw, bw in CL:
        ids = torch.tensor([tok(p)["input_ids"]], device=dev)
        pr = F.softmax(model(ids).logits[0, -1].float(), -1)
        top = pr.topk(5); pa, pb = pr[a].sum().item(), pr[b].sum().item()
        out.append({"kind": k, "p_right": round(pa, 4), "p_wrong": round(pb, 4), "ok": pa > pb, "top": [[tok.decode([i]), round(v, 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())]})
    return {"right": sum(o["ok"] for o in out), "n": len(out), "mean_p_right": round(float(np.mean([o["p_right"] for o in out])), 4), "items": out}
@torch.no_grad()
def greedy(model, prompt, n=90, temp=0.0, seed=0):
    torch.manual_seed(seed); ids = torch.tensor([tok(prompt)["input_ids"]], device=dev)
    for _ in range(n):
        lg = model(ids[:, -256:]).logits[0, -1].float()
        nx = lg.argmax() if temp == 0 else torch.multinomial(F.softmax(lg / temp, -1), 1)[0]
        if nx.item() == EOS: break
        ids = torch.cat([ids, nx.view(1, 1)], 1)
    return tok.decode(ids[0, len(tok(prompt)["input_ids"]):])
STORY = ["Once upon a time, there was a little girl named Lily. She loved to play outside. One day,",
         "Sara and Ben are playing in the snow. They make a big snowman with a hat and a scarf. But then a big dog comes. The dog",
         "Tom and Jane are friends. One day, Jane goes to Tom's house. Tom has a big pot of soup. He wants to share it with Jane."]

# ---- data: same number of tokens from each source
NTOK = 60_000_000
def take(ds, field, limit, joiner):
    buf, n = [], 0
    for ex in ds:
        t = ex[field].strip()
        if not t or (field == "text" and t.startswith("=")): continue
        ii = tok(t)["input_ids"] + [EOS]; buf.append(np.array(ii, np.uint16)); n += len(ii)
        if n >= limit: break
    return np.concatenate(buf)[:limit]
log("loading TinyStories")
ts_tr = take(load_dataset("roneneldan/TinyStories", split="train", streaming=True), "text", NTOK, "")
ts_va = take(load_dataset("roneneldan/TinyStories", split="validation", streaming=True), "text", 600_000, "")
log("loading WikiText-103")
wk_tr = take(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True), "text", NTOK, "")
wk_va = take(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True), "text", 600_000, "")
log("tokens", len(ts_tr), len(wk_tr), len(ts_va), len(wk_va))
R["data"] = {"tokens_each": int(NTOK), "tiny_val": int(len(ts_va)), "wiki_val": int(len(wk_va))}

# ---- A. train two identical models
CTX, BS, STEPS, LR = 256, 64, 3600, 2e-3
SNAP = [0, 50, 150, 300, 600, 1200, 2400, 3600]
def batch(arr, rng):
    ix = rng.integers(0, len(arr) - CTX - 1, BS)
    x = np.stack([arr[i:i + CTX + 1] for i in ix]).astype(np.int64)
    x = torch.from_numpy(x).to(dev); return x[:, :-1], x[:, 1:]
@torch.no_grad()
def val_loss(model, arr):
    model.eval(); ls = []
    for i in range(0, min(len(arr) - CTX - 1, 60 * CTX), CTX):
        x = torch.from_numpy(arr[i:i + CTX + 1].astype(np.int64)).to(dev)[None]
        with torch.autocast("cuda", dtype=torch.float16): ls.append(F.cross_entropy(model(x[:, :-1]).logits.float()[0], x[0, 1:]).item())
    model.train(); return round(float(np.mean(ls)), 4)
def train(name, arr):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    cfg = GPT2Config(vocab_size=len(tok), n_positions=CTX, n_embd=256, n_layer=4, n_head=8, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg).to(dev); npar = sum(p.numel() for p in m.parameters()); nemb = m.transformer.wte.weight.numel() + m.transformer.wpe.weight.numel()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1); sc = torch.cuda.amp.GradScaler()
    hist, snaps, t = [], {}, time.time()
    for s in range(STEPS + 1):
        if s in SNAP:
            m.eval(); snaps[s] = {"tiny_val": val_loss(m, ts_va), "wiki_val": val_loss(m, wk_va), "cloze": cloze(m), "stories": [greedy(m, p, 70) for p in STORY], "minutes": round((time.time() - t) / 60, 2)}
            m.train(); log(name, s, snaps[s]["tiny_val"], snaps[s]["wiki_val"], snaps[s]["cloze"]["right"], repr(snaps[s]["stories"][0][:120]))
        if s == STEPS: break
        lr = LR * min(1, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / STEPS)))
        for g in opt.param_groups: g["lr"] = lr
        x, y = batch(arr, rng)
        with torch.autocast("cuda", dtype=torch.float16): loss = F.cross_entropy(m(x).logits.float().view(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); sc.step(opt); sc.update()
        if s % 25 == 0: hist.append([s, round(loss.item(), 4)])
    return m, {"params": npar, "params_outside_word_table": npar - nemb, "steps": STEPS, "batch": BS, "ctx": CTX, "tokens_seen": STEPS * BS * CTX, "train_loss": hist, "snaps": snaps, "minutes": round((time.time() - t) / 60, 1)}
mt, R["tiny"] = train("tiny", ts_tr); R["gpu"] = torch.cuda.get_device_name(0)
json.dump(R, open(OUT / "exp.json", "w"), indent=1)
mw, R["wiki"] = train("wiki", wk_tr); json.dump(R, open(OUT / "exp.json", "w"), indent=1)

# top-8 next-word choices while our TinyStories model writes one story (for the 3D scene)
@torch.no_grad()
def trace(model, prompt, n=36):
    ids = torch.tensor([tok(prompt)["input_ids"]], device=dev); steps = []
    for _ in range(n):
        pr = F.softmax(model(ids).logits[0, -1].float(), -1); tp = pr.topk(8)
        steps.append({"pick": tok.decode([tp.indices[0].item()]), "top": [[tok.decode([i]), round(v, 4)] for v, i in zip(tp.values.tolist(), tp.indices.tolist())]})
        ids = torch.cat([ids, tp.indices[:1].view(1, 1)], 1)
    return steps
R["trace"] = {"prompt": STORY[0], "tiny": trace(mt, STORY[0]), "wiki": trace(mw, STORY[0])}

# ---- C. copy check on our TinyStories model: 50 stories at temperature 0.8 from validation beginnings
def grams(a, k=4):
    a = a.astype(np.int64); return a[:-3] * (1 << 48) + a[1:-2] * (1 << 32) + a[2:-1] * (1 << 16) + a[3:] if len(a) >= k else np.zeros(0, np.int64)
G = np.unique(grams(ts_tr)); vs = tok.decode(ts_va[:400000].astype(np.int64)).split(tok.eos_token)
starts = [s.strip() for s in vs if len(s.split()) > 60][:50]; novel, tot, ex = 0, 0, []
for i, s in enumerate(starts):
    w = s.split(); pr = " ".join(w[:int(len(w) * 0.4)]); g = greedy(mt, pr, 120, 0.8, i)
    gi = np.array(tok(" " + g)["input_ids"], np.int64)
    if len(gi) < 8: continue
    gg = grams(gi); nv = int((~np.isin(gg, G)).sum()); novel += nv; tot += len(gg)
    if i < 3: ex.append({"prompt": pr, "ours": g, "new_4grams": nv, "all_4grams": len(gg)})
R["copy_check"] = {"stories": len(starts), "four_token_pieces": tot, "never_in_training_text": novel, "share_new": round(novel / max(tot, 1), 4), "training_tokens_checked": int(len(ts_tr)), "examples": ex}
log("copy check", R["copy_check"]["share_new"]); json.dump(R, open(OUT / "exp.json", "w"), indent=1)
del mt, mw; torch.cuda.empty_cache()

# ---- B. released models
REL = [("TinyStories-1M", "roneneldan/TinyStories-1M"), ("TinyStories-3M", "roneneldan/TinyStories-3M"), ("TinyStories-8M", "roneneldan/TinyStories-8M"),
       ("TinyStories-28M", "roneneldan/TinyStories-28M"), ("TinyStories-33M", "roneneldan/TinyStories-33M"), ("GPT-2 small", "gpt2"), ("GPT-2 XL", "gpt2-xl")]
R["released"] = {}
for name, rid in REL:
    try:
        m = AutoModelForCausalLM.from_pretrained(rid, torch_dtype=torch.float16 if "xl" in rid else torch.float32).to(dev).eval()
        R["released"][name] = {"repo": rid, "params": sum(p.numel() for p in m.parameters()), "cloze": cloze(m), "stories": [greedy(m, p, 90) for p in STORY], "tiny_val": val_loss(m, ts_va)}
        log(name, R["released"][name]["params"], R["released"][name]["cloze"]["right"], R["released"][name]["tiny_val"])
        del m; torch.cuda.empty_cache()
    except Exception as e: log("FAILED", name, e); R["released"][name] = {"error": str(e)[:300]}
    json.dump(R, open(OUT / "exp.json", "w"), indent=1)
R["finished_after_min"] = round((time.time() - T0) / 60, 1); json.dump(R, open(OUT / "exp.json", "w"), indent=1)
api = HfApi(token=tok_hf); api.create_repo("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model", private=True, exist_ok=True)
api.upload_file(path_or_fileobj=str(OUT / "exp.json"), path_in_repo="tinystories/exp/exp.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
print("UPLOADED", flush=True)
