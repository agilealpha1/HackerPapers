# Our own test for "Textbooks Are All You Need" (phi-1). Runs on a Colab GPU.
# HumanEval (164 problems), greedy decoding, pass@1, generated code executed with the official tests in a subprocess.
# Models: microsoft/phi-1 (1.3B, ~7B unique training tokens) vs Salesforce/codegen-2B-mono (2.7B, ~577B tokens, per the paper's Table 1 family).
# Two prompt variants: "clean" (the original prompt) and "typos" (seeded letter swaps inside the docstring prose; code lines and >>> examples untouched),
# to test the paper's Appendix B claim that phi-1 is sensitive to errors in the prompt.
# Each (model, variant) result is uploaded to HF as soon as it is done, so a lost session resumes where it stopped.
import os, re, json, time, random, subprocess, tempfile, pathlib
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import HfApi, hf_hub_download

tok_hf = os.environ["HF_TOKEN"]; api = HfApi(token=tok_hf); REPO = "YOUR_HF_USERNAME/YOUR_PRIVATE_REPO"; PFX = "textbooks/exp"
OUT = pathlib.Path("/content/he"); OUT.mkdir(exist_ok=True)
dev = "cuda"; print("gpu", torch.cuda.get_device_name(0), flush=True)
DS = list(load_dataset("openai/openai_humaneval", split="test")); print("problems", len(DS), flush=True)
MODELS = {"phi-1": "microsoft/phi-1", "codegen-2B-mono": "Salesforce/codegen-2B-mono"}
STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert "]
BATCH, MAXNEW = 8, 384

def typos(prompt, seed):
    """seeded letter swaps in the docstring prose only: stops at the first example (>>>, 'example', 'Example');
    code, signatures and expected outputs are untouched"""
    rng = random.Random(seed); out = []; inside = done = False
    def sw(m):
        w = m.group(0)
        if len(w) >= 4 and rng.random() < .3:
            k = rng.randrange(1, len(w) - 2); return w[:k] + w[k + 1] + w[k] + w[k + 2:]
        return w
    for line in prompt.split("\n"):
        q = line.count('"""') + line.count("'''")
        if q and not inside:      # opening line: perturb only the text after the quotes
            k = max(line.find('"""'), line.find("'''")) + 3
            if not done and q == 1: line = line[:k] + re.sub(r"[A-Za-z]+", sw, line[k:])
            inside = q % 2 == 1; out.append(line); continue
        if inside:
            if ">>>" in line or re.search(r"\bexamples?\b|for example", line, re.I): done = True
            if q: inside = False
            if not done and not q: line = re.sub(r"[A-Za-z]+", sw, line)
        out.append(line)
    return "\n".join(out)

def cut(s):
    k = min([s.find(x) for x in STOPS if s.find(x) >= 0] + [len(s)]); return s[:k]

def run_tests(prob, completion):
    prog = prob["prompt"] + completion + "\n\n" + prob["test"] + f"\ncheck({prob['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f: f.write(prog); fn = f.name
    try:
        r = subprocess.run(["python", fn], capture_output=True, timeout=10, text=True)
        return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:160]
    except subprocess.TimeoutExpired: return False, "timeout"
    finally: os.unlink(fn)

def have(name):
    try: return json.loads(pathlib.Path(hf_hub_download(REPO, f"{PFX}/{name}.json", token=tok_hf, force_download=True)).read_text())
    except Exception as e: print("not yet", name, type(e).__name__, flush=True); return None

results = {}
for mk, mid in MODELS.items():
    todo = [v for v in ("clean", "typos") if have(f"{mk}_{v}") is None]
    for v in ("clean", "typos"):
        if v not in todo: results[f"{mk}_{v}"] = have(f"{mk}_{v}")
    if not todo: continue
    tk = AutoTokenizer.from_pretrained(mid); tk.pad_token = tk.eos_token; tk.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).to(dev).eval()
    nparam = sum(p.numel() for p in model.parameters()); print(mk, "params", nparam, flush=True)
    for v in todo:
        prompts = [p["prompt"] if v == "clean" else typos(p["prompt"], i) for i, p in enumerate(DS)]
        rows, t0 = [], time.time()
        for b in range(0, len(DS), BATCH):
            enc = tk(prompts[b:b + BATCH], return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=tk.eos_token_id)
            for j, seq in enumerate(g):
                i = b + j; comp = cut(tk.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True))
                ok, err = run_tests(DS[i], comp)   # tests always run on the ORIGINAL prompt's function header + the model's body
                rows.append(dict(task=DS[i]["task_id"], ok=ok, err=err, completion=comp, prompt=prompts[i] if v == "typos" else None))
            print(mk, v, len(rows), "passed", sum(r["ok"] for r in rows), f"{time.time() - t0:.0f}s", flush=True)
        res = dict(model=mk, hf_id=mid, params=nparam, variant=v, n=len(rows), passed=sum(r["ok"] for r in rows), seconds=round(time.time() - t0, 1),
                   gpu=torch.cuda.get_device_name(0), decoding="greedy", max_new_tokens=MAXNEW, rows=rows)
        p = OUT / f"{mk}_{v}.json"; p.write_text(json.dumps(res)); api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{PFX}/{mk}_{v}.json", repo_id=REPO, repo_type="model")
        results[f"{mk}_{v}"] = res; print("RESULT", mk, v, res["passed"], "/", res["n"], flush=True)
    del model; torch.cuda.empty_cache()

summary = {k: dict(passed=r["passed"], n=r["n"], params=r["params"]) for k, r in results.items()}
(OUT / "summary.json").write_text(json.dumps(summary)); api.upload_file(path_or_fileobj=str(OUT / "summary.json"), path_in_repo=f"{PFX}/summary.json", repo_id=REPO, repo_type="model")
print(summary); print("UPLOADED", flush=True)
