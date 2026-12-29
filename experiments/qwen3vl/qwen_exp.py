"""Qwen3-VL: our own tests on real weights (Colab, one GPU with 80+ GB). Stages run as separate processes; each result is uploaded at once.
 bench <repo>: vLLM, BF16, greedy. Accuracy on the drawn tests, text twins, needle with and without time stamps, speed.
 route       : transformers. Which experts fire for picture tokens and for word tokens; switch experts off; switch DeepStack off."""
import base64, collections, io, json, os, pathlib, re, shutil, subprocess, sys, time, zlib
ROOT = pathlib.Path("/content/qvl"); OUT = ROOT / "out"; PRE = "qwen3vl-exp"; REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"
M = {"moe30": "Qwen/Qwen3-VL-30B-A3B-Instruct", "dense32": "Qwen/Qwen3-VL-32B-Instruct", "dense4": "Qwen/Qwen3-VL-4B-Instruct"}
def up(p, name=None):
    from huggingface_hub import HfApi
    for _ in range(4):
        try: HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(path_or_fileobj=str(p), path_in_repo=f"{PRE}/{name or p.name}", repo_id=REPO, repo_type="model"); return
        except Exception as e: print("upload retry", type(e).__name__, flush=True); time.sleep(10)
def score(t, s):
    a, s = t["a"], s.strip(); T = t["task"]
    if T == "read": return float(re.sub(r"\W", "", s.upper()) == a)
    if T in ("count", "chart"):
        n = re.findall(r"-?\d+\.?\d*", s); return float(bool(n) and abs(float(n[-1]) - a) <= (0 if T == "count" else 3))
    if T == "grid": return float(a[0] in s.lower() and a[1] in s.lower())
    n = [float(x) for x in re.findall(r"-?\d+\.?\d*", s.replace("bbox_2d", ""))]
    if T == "locate":
        if len(n) < 4: return 0.0
        b = n[:4]; i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); u = (a[2] - a[0]) * (a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - i
        return float(i / max(u, 1e-9) >= .5)
    return float(len(n) >= 2 and round(n[0]) == a[0] and round(n[1]) == a[1])
def msgs(t, text=False, stamps=True):
    from PIL import Image
    if text: return [dict(role="user", content=[dict(type="text", text=t["text"] + "\n\n" + t["q"])])]
    c = []
    for j, f in enumerate(t["imgs"]):
        if t["task"] == "needle" and stamps: c.append(dict(type="text", text=f"<{j}.0 seconds>"))
        c.append(dict(type="image", image=Image.open(ROOT / "sim/tests" / f).convert("RGB")))
    return [dict(role="user", content=c + [dict(type="text", text=t["q"])])]
def bench(key):
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    import torch
    T = json.loads((ROOT / "sim/tests.json").read_text()); repo = M[key]; pr = AutoProcessor.from_pretrained(repo)
    llm = LLM(model=repo, dtype="bfloat16", max_model_len=40960, gpu_memory_utilization=.92, limit_mm_per_prompt={"image": 256, "video": 0}, enable_prefix_caching=False, max_num_seqs=64, seed=0)
    def req(m):
        im = [c["image"] for c in m[0]["content"] if c["type"] == "image"]; d = dict(prompt=pr.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
        if im: d["multi_modal_data"] = {"image": im}
        return d
    def ask(L, n=48): return llm.generate(L, SamplingParams(temperature=0, max_tokens=n))
    R = dict(model=repo, gpu=torch.cuda.get_device_name(0), rows=[])
    for name, sel, kw in (("image", [t for t in T if t["task"] != "needle"], {}), ("text", [t for t in T if "text" in t], dict(text=True)), ("stamps", [t for t in T if t["task"] == "needle"], {}), ("nostamps", [t for t in T if t["task"] == "needle"], dict(stamps=False))):
        o = ask([req(msgs(t, **kw)) for t in sel])
        for t, x in zip(sel, o): R["rows"].append(dict(id=t["id"], cond=name, task=t["task"], level=t["level"], out=x.outputs[0].text, ok=score(t, x.outputs[0].text), ntok=len(x.prompt_token_ids)))
        C = collections.defaultdict(list); [C[r["task"], r["level"]].append(r["ok"]) for r in R["rows"] if r["cond"] == name]
        print("ACC", key, name, {f"{a}/{b}": round(sum(v) / len(v), 3) for (a, b), v in C.items()}, flush=True)
    # speed: same prompt, 256 forced tokens, one user and 64 users, 5 repeats, first is warm-up
    t = T[0]; S = []
    for bs in (1, 64):
        for k in range(6):
            q = [req(msgs(t)) for _ in range(bs)]; sp = lambda n: SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
            a = time.time(); llm.generate(q, sp(1), use_tqdm=False); b = time.time(); llm.generate(q, sp(257), use_tqdm=False); c = time.time()
            if k: S.append(dict(users=bs, first=b - a, tok_s=256 * bs / ((c - b) - (b - a))))
    R["speed"] = S; print("SPEED", key, {bs: round(sorted(x["tok_s"] for x in S if x["users"] == bs)[2], 1) for bs in (1, 64)}, flush=True)
    p = OUT / f"bench_{key}.json"; p.write_text(json.dumps(R)); up(p)
def route():
    import torch, torch.nn.functional as TF, numpy as np
    from transformers import AutoProcessor, AutoModelForImageTextToText, __version__ as tv
    T = json.loads((ROOT / "sim/tests.json").read_text()); pr = AutoProcessor.from_pretrained(M["moe30"]); pr.tokenizer.padding_side = "left"
    md = AutoModelForImageTextToText.from_pretrained(M["moe30"], dtype=torch.bfloat16, device_map="cuda").eval(); cfg = md.config.text_config; NL, NE, K = cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok
    L = md.model.language_model.layers; vis = md.model.visual; IMG = md.config.image_token_id; assert len(L) == NL; print("transformers", tv, "layers", NL, "experts", NE, "top", K, "deepstack", md.config.vision_config.deepstack_visual_indexes, flush=True)
    st = dict(kind=None, off=None, rec=None); cnt = {}
    def hook(i):
        def f(mod, inp, out):
            h = inp[0]; h2 = h.reshape(-1, h.shape[-1]); lg = TF.linear(h2.to(mod.weight.dtype), mod.weight).float()
            if st["off"] is not None: lg = lg.clone(); lg[:, st["off"][i]] = -1e9
            if st["kind"] is not None:
                top = lg.topk(K, -1).indices; kd = st["kind"].reshape(-1)
                if kd.numel() == top.shape[0]:
                    for n, c in ((0, "img"), (1, "txt")):
                        m = kd == n
                        if m.any(): cnt.setdefault((st["name"], c), np.zeros((NL, NE)))[i] += torch.bincount(top[m].reshape(-1), minlength=NE).cpu().numpy()
                    if st["rec"] is not None: st["rec"][i] = lg.topk(K, -1).indices.cpu().numpy()
            if st["off"] is None: return None
            if torch.is_tensor(out): return lg.reshape(out.shape).to(out.dtype)
            p = lg.softmax(-1); v, ix = p.topk(K, -1); v = v / v.sum(-1, keepdim=True)
            return (p.to(out[0].dtype).reshape(out[0].shape), v.to(out[1].dtype).reshape(out[1].shape), ix.reshape(out[2].shape))
        return f
    for i in range(NL): L[i].mlp.gate.register_forward_hook(hook(i))
    ds = dict(off=False)
    for g in vis.deepstack_merger_list: g.register_forward_hook(lambda m, a, o: o * 0 if ds["off"] else None)
    def enc(ms): return pr.apply_chat_template(ms, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
    @torch.no_grad()
    def gen(sel, bs=16, n=40, **kw):
        o = []
        for a in range(0, len(sel), bs):
            b = enc([msgs(t, **kw) for t in sel[a:a + bs]]); g = md.generate(**b, max_new_tokens=n, do_sample=False); o += pr.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
        return o
    @torch.no_grad()
    def count(name, ms):
        for a in range(0, len(ms), 8):
            b = enc(ms[a:a + 8]); ids, am = b["input_ids"], b["attention_mask"]; k = torch.where(am == 0, -1, torch.where(ids == IMG, 0, 1)); st.update(kind=k, name=name); md(**b, logits_to_keep=1); st["kind"] = None
    img = [t for t in T if t["task"] != "needle"]; by = lambda k, r=None: [t for t in img if t["task"] == k and (r is None or int(t["id"][-2:]) % 2 == r)]
    tw = [t for t in img if "text" in t]
    # calibration = even-numbered items; every accuracy below is on the odd-numbered items only
    for k in ("read", "count", "chart", "grid", "locate"):
        for r in (0, 1): count(f"{k}:{r}", [msgs(t) for t in by(k, r)])
    for r in (0, 1): count(f"twins:{r}", [msgs(t, text=True) for t in tw if int(t["id"][-2:]) % 2 == r])
    PROSE = dict(english="The old bridge was closed for repairs in the spring, so the farmers carried their fruit to the market by boat and came home after dark.", chinese="\u6625\u5929\u8001\u6865\u56e0\u7ef4\u4fee\u800c\u5173\u95ed\uff0c\u519c\u6c11\u4eec\u53ea\u597d\u7528\u8239\u628a\u6c34\u679c\u8fd0\u5230\u96c6\u5e02\uff0c\u5929\u9ed1\u4ee5\u540e\u624d\u56de\u5bb6\u3002", code="def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] <= b[0] else b.pop(0))\n    return out + a + b", math="Let x be the number of boxes. Then 3x + 7 = 52, so 3x = 45 and x = 15. Check: 3 * 15 + 7 = 52.")
    for k, v in PROSE.items(): count(k, [[dict(role="user", content=[dict(type="text", text=v)])]])
    np.savez_compressed(OUT / "route_counts.npz", **{f"{a}|{b}": v for (a, b), v in cnt.items()}); up(OUT / "route_counts.npz"); print("ROUTE counts", {f"{a}|{b}": int(v[0].sum() / K) for (a, b), v in cnt.items()}, flush=True)
    # one picture per task in full: all chosen experts for every token, for the 3D scene
    rec = {}
    for tid in ("read_24_00", "count_6-10_00", "chart_8_00", "grid_6_00", "locate_60_00"):
        t = next(x for x in img if x["id"] == tid); b = enc([msgs(t)]); st.update(kind=torch.where(b["input_ids"] == IMG, 0, 1), name="_one", rec=[None] * NL)
        with torch.no_grad(): md(**b, logits_to_keep=1)
        rec[tid] = np.stack(st["rec"]).astype(np.uint8); rec[tid + "|ids"] = b["input_ids"][0].cpu().numpy(); rec[tid + "|grid"] = b["image_grid_thw"][0].cpu().numpy(); st.update(kind=None, rec=None)
    np.savez_compressed(OUT / "route_one.npz", **rec); up(OUT / "route_one.npz")
    # switch experts off. picture lovers: highest (picture share - word share), chosen on even items
    fr = lambda kind, r: (lambda x: x / x.sum(1, keepdims=True))(sum(cnt[f"{k}:{r}", kind] for k in ("read", "count", "chart", "grid", "locate")))
    wd = lambda r: (lambda x: x / x.sum(1, keepdims=True))(cnt[f"twins:{r}", "txt"]); d = fr("img", 0) - wd(0); rng = np.random.default_rng(0); Q = {}
    odd = [t for t in img if int(t["id"][-2:]) % 2]; oddt = [t for t in odd if "text" in t]
    def test(name, off, dsoff=False, texts=True):
        st["off"] = None if off is None else torch.tensor(np.array(off), device="cuda"); ds["off"] = dsoff; t0 = time.time()
        for c, sel, kw in (("image", odd, {}),) + ((("text", oddt, dict(text=True)),) if texts else ()):
            o = gen(sel, **kw); Q[f"{name}|{c}"] = [dict(id=t["id"], task=t["task"], level=t["level"], out=x, ok=score(t, x)) for t, x in zip(sel, o)]
            C = collections.defaultdict(list); [C[r["task"]].append(r["ok"]) for r in Q[f"{name}|{c}"]]; print("OFF", name, c, {k: round(sum(v) / len(v), 3) for k, v in C.items()}, f"{time.time() - t0:.0f}s", flush=True)
        st["off"] = None; ds["off"] = False; (OUT / "route_off.json").write_text(json.dumps(Q)); up(OUT / "route_off.json")
    test("none", None); test("deepstack_off", None, dsoff=True, texts=False)
    for n in (8, 16, 32):
        test(f"picture{n}", [np.argsort(-d[i])[:n].copy() for i in range(NL)]); test(f"word{n}", [np.argsort(d[i])[:n].copy() for i in range(NL)]); test(f"random{n}", [rng.choice(NE, n, replace=False) for _ in range(NL)])
def main():
    sh = lambda c: subprocess.run(c, shell=True).returncode
    mem = int(subprocess.check_output("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True).split()[0]); print("GPU", subprocess.check_output("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True).decode().strip(), "disk", shutil.disk_usage("/content").free // 10**9, "GB free", flush=True)
    if mem < 70000: print("GPU_TOO_SMALL", flush=True); return
    OUT.mkdir(parents=True, exist_ok=True); sh("pip install -q -U vllm accelerate huggingface_hub 2>&1 | tail -2")
    import matplotlib; os.environ.update(QVL_ROOT=str(ROOT), QVL_FONTS=str(pathlib.Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"), HF_HUB_DISABLE_PROGRESS_BARS="1", VLLM_LOGGING_LEVEL="WARNING", TOKENIZERS_PARALLELISM="false")
    (ROOT / "mt.py").write_text(zlib.decompress(base64.b64decode(MT)).decode()); (ROOT / "exp.py").write_text(zlib.decompress(base64.b64decode(ME)).decode()); assert sh(f"cd {ROOT} && python mt.py") == 0
    sh(f"cd {ROOT} && zip -q -r out/tests.zip sim -x '*needle*'"); up(OUT / "tests.zip"); bad = []
    for s in ("bench dense4", "bench moe30", "route", "bench dense32"):
        t0 = time.time(); print("STAGE", s, "disk", shutil.disk_usage("/content").free // 10**9, "GB", flush=True)
        if s == "bench dense32": shutil.rmtree(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-30B-A3B-Instruct", ignore_errors=True)
        r = sh(f"cd {ROOT} && python exp.py {s} > {s.replace(' ', '_')}.log 2>&1"); lg = (ROOT / f"{s.replace(' ', '_')}.log").read_text(errors="replace"); print("\n".join(l for l in lg.splitlines() if re.match(r"(ACC|SPEED|ROUTE|OFF|transformers)", l)), flush=True); print("STAGE_END", s, "exit", r, f"{time.time() - t0:.0f}s", flush=True)
        if r: bad.append(s); print(lg[-2500:], flush=True)
    print("QVL_DONE", "failed:", bad, flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["bench"]: bench(a[1])
    elif a[:1] == ["route"]: route()
    else: main()
