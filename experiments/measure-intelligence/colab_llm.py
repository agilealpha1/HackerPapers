"""Our own test (Colab GPU): open language models given ARC tasks as text.

Each task is written as rows of digits (one digit per cell, one line per row): the demonstration pairs, then
the test input. The model writes the output grid. One try per test input (greedy decoding); the paper allows
3 tries, so this is a stricter setting. Solved = every test output of the task exactly right.
Prompts longer than CTX (8000) tokens are not asked and count as not solved (reported separately).
GPUs with bfloat16 (L4, A100) load the models in bfloat16; a T4 loads the 7B model in 4-bit (bitsandbytes nf4).
Results go to sim/llm.json (uploaded to a private HF repo)."""
import json, os, subprocess, time, pathlib, re

def run(c): print(">>>", c, flush=True); subprocess.run(c, shell=True, check=True)
run("nvidia-smi --query-gpu=name,memory.total --format=csv")
run("pip install -q -U transformers accelerate bitsandbytes huggingface_hub")
run("rm -rf ARC && git clone -q --depth 1 https://github.com/fchollet/ARC-AGI ARC")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import HfApi

T0 = time.time(); tok_hf = os.environ["HF_TOKEN"].strip(); OUT = pathlib.Path("out"); OUT.mkdir(exist_ok=True)
MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]; CTX = 8000; BUDGET = 48000 if torch.cuda.get_device_capability()[0] >= 8 else 20000
BF16 = torch.cuda.get_device_capability()[0] >= 8

def gtxt(g): return "\n".join("".join(str(v) for v in r) for r in g)
def prompt(task, ti):
    s = ["Each example turns an input grid into an output grid by the same hidden rule. Digits are colours.", ""]
    for k, p in enumerate(task["train"], 1):
        s += [f"Example {k} input:", gtxt(p["input"]), f"Example {k} output:", gtxt(p["output"]), ""]
    s += ["Test input:", gtxt(task["test"][ti]["input"]), "", "Write only the test output grid, one row per line, digits only."]
    return "\n".join(s)
def parse(text):
    rows = []
    for line in text.strip().splitlines():
        l = re.sub(r"[^0-9]", "", line)
        if l: rows.append([int(c) for c in l])
        elif rows: break
    return rows if rows and len({len(r) for r in rows}) == 1 else None

tasks = {}
for split in ("training", "evaluation"):
    for f in sorted(pathlib.Path("ARC/data", split).glob("*.json")): tasks[(split, f.stem)] = json.loads(f.read_text())
res = {"started_utc": time.strftime("%Y-%m-%d %H:%M"), "tries": 1, "ctx": CTX, "models": {}, "loaded_as": {}}
# checkpoint: every answered prompt is kept in DONE and uploaded every 10 minutes, so a lost session loses at most 10 minutes
from huggingface_hub import hf_hub_download
REPO, CK = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", "measure/exp/llm_checkpoint.json"
api = HfApi(token=tok_hf)
try: DONE = json.loads(pathlib.Path(hf_hub_download(REPO, CK, token=tok_hf, force_download=True)).read_text()); print("resumed", len(DONE), flush=True)
except Exception as e: DONE = {}; print("no checkpoint", type(e).__name__, flush=True)
last_up = [time.time()]
def save(force=False):
    if not force and time.time() - last_up[0] < 600: return
    (OUT / "ck.json").write_text(json.dumps(DONE)); api.upload_file(path_or_fileobj=str(OUT / "ck.json"), path_in_repo=CK, repo_id=REPO, repo_type="model"); last_up[0] = time.time(); print("checkpoint", len(DONE), flush=True)
for mname in MODELS:
    t1 = time.time(); tok = AutoTokenizer.from_pretrained(mname); tok.padding_side = "left"
    four = (not BF16) and "7B" in mname
    kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)) if four else dict(torch_dtype=torch.bfloat16 if BF16 else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(mname, device_map="cuda", attn_implementation="sdpa", **kw).eval()
    res["loaded_as"][mname] = "4-bit nf4" if four else ("bfloat16" if BF16 else "float16")
    items = []
    for (split, tid), t in tasks.items():
        for ti in range(len(t["test"])):
            msg = tok.apply_chat_template([{"role": "user", "content": prompt(t, ti)}], tokenize=False, add_generation_prompt=True)
            want = t["test"][ti]["output"]; ids = tok(msg)["input_ids"]
            it = dict(split=split, id=tid, ti=ti, msg=msg, n=len(ids), want=want, need=len(want) * (len(want[0]) + 1) + 24, key=f"{mname}|{res['loaded_as'][mname]}|{split}|{tid}|{ti}")
            if it["key"] in DONE: it.update(DONE[it["key"]])
            items.append(it)
    ask = sorted([it for it in items if it["n"] <= CTX and it["key"] not in DONE], key=lambda it: it["n"]); i = 0; done = 0; print(mname, "to ask", len(ask), flush=True)
    while i < len(ask):
        L = ask[i]["n"]; bs = max(1, min(32, BUDGET // (L + 1200))); batch = ask[i:i + bs]; i += bs
        def gen(batch):
            try:
                enc = tok([it["msg"] for it in batch], return_tensors="pt", padding=True).to("cuda")
                mx = min(max(it["need"] for it in batch) + 40, 1000)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=mx, do_sample=False, pad_token_id=tok.eos_token_id)
                for it, o in zip(batch, out):
                    txt = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True); it["text"] = txt[:1500]; it["right"] = parse(txt) == it["want"]
                    DONE[it["key"]] = {"right": it["right"], "text": it["text"][:400]}
            except torch.cuda.OutOfMemoryError:
                enc = out = None; torch.cuda.empty_cache()
                if len(batch) == 1: batch[0]["oom"] = True; DONE[batch[0]["key"]] = {"oom": True}; print("OOM single", batch[0]["id"], batch[0]["n"], flush=True); return
                h = len(batch) // 2; gen(batch[:h]); gen(batch[h:])
        gen(batch); save()
        done += len(batch)
        if done % 25 < bs: print(mname, done, "/", len(ask), round((time.time() - t1) / 60, 1), "min", flush=True)
    per = {}
    for it in items: per.setdefault((it["split"], it["id"]), []).append(it)
    out = {}
    for split in ("training", "evaluation"):
        ks = [k for k in per if k[0] == split]
        solved = [k[1] for k in ks if all(it.get("right") for it in per[k])]
        skipped = [k[1] for k in ks if any(it["n"] > CTX for it in per[k])]
        oom = [k[1] for k in ks if any(it.get("oom") for it in per[k])]
        out[split] = dict(tasks=len(ks), solved=len(solved), not_asked_too_long=len(skipped), out_of_memory=len(oom), solved_ids=solved)
    out["eval_examples"] = {it["id"]: dict(right=it.get("right"), text=it.get("text")) for it in items if it["split"] == "evaluation" and "text" in it and it["ti"] == 0}
    out["minutes"] = round((time.time() - t1) / 60, 1); res["models"][mname] = out
    print(mname, {s: {k: v for k, v in out[s].items() if k != "solved_ids"} for s in ("training", "evaluation")}, out["minutes"], "min", flush=True)
    del model; import gc; gc.collect(); torch.cuda.empty_cache()
    (OUT / "llm.json").write_text(json.dumps(res)); save(True)

res["gpu"] = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
res["finished_after_min"] = round((time.time() - T0) / 60, 1); (OUT / "llm.json").write_text(json.dumps(res))
api.create_repo("YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model", private=True, exist_ok=True)
api.upload_file(path_or_fileobj=str(OUT / "llm.json"), path_in_repo="measure/exp/llm.json", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model")
print("UPLOADED", flush=True)
