# Our own test (not from the paper) for Gloaguen et al. 2026, "Evaluating AGENTS.md". Runs on a Colab GPU.
# A miniature CTXBENCH: 12 tiny Python repos (scripts/minirepos.py), 24 tasks (12 plain fixes, 12 that must follow a
# house rule already visible in the code). An open code model (Qwen2.5-Coder, Apache-2.0) solves each task in ONE shot
# (no agent loop, no tools) in three settings, as in the paper:
#   NONE  no context file
#   LLM   an AGENTS.md the same model writes from the repo first (an /init-style prompt)
#   DEV   a short hand-written AGENTS.md stating the house rule and the test command
# 5 samples per task and setting (temperature 0.7). Success = every hidden test passes. Cost proxy = tokens in + out.
# Also: does the answer use the repo's helper (e.g. round_half_up) — the analogue of the paper's "mentioned tool" check.
import json, os, pathlib, random, re, subprocess, sys, tempfile, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import HfApi
exec(compile(MINIREPOS_SRC, "minirepos", "exec"))          # defines R and RUNNER (injected by build_combined.py)
out = pathlib.Path("out"); out.mkdir(exist_ok=True); t_all = time.time()
mem = torch.cuda.get_device_properties(0).total_memory / 2**30
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct" if mem >= 22 else "Qwen/Qwen2.5-Coder-3B-Instruct"
res = dict(gpu=torch.cuda.get_device_name(0), model=MODEL, samples=5, temperature=0.7)
print("GPU", res["gpu"], round(mem, 1), "GB ->", MODEL, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dt, device_map="cuda:0").eval()

HELPERS = dict(invoicing=["round_half_up"], inventory=["InventoryError"], settings=["norm_key", "get_str"], calendar=["fmt", "next_business_day"],
               wallet=["log.event"], weather=["q2"], tags=["canon", "normalise"], usersapi=["err(", "ok("], orders=["new_id"],
               shipping=["flags.enabled"], reports=["data_dir"], taskqueue=["order_key"])
def repo_text(files):
    return "\n\n".join(f"### {p}\n```{'markdown' if p.endswith('.md') else 'python'}\n{c}```" for p, c in files.items())
def chat(user):
    return tok.apply_chat_template([{"role": "system", "content": "You are a careful coding agent working inside a Python repository."},
                                    {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
INIT = ("Please analyze this codebase and create an AGENTS.md file for coding agents. Include an overview of the codebase and its structure, "
        "how to run the tests, and the code style and conventions the code follows. Reply with the file content only.\n\nRepository:\n\n")
def solve_prompt(r, ctx, task):
    head = f"The repository contains this AGENTS.md:\n```markdown\n{ctx}\n```\n\n" if ctx else ""
    return chat(head + "Repository:\n\n" + repo_text(r["files"]) + f"\n\nTask:\n{task['issue']}\n\n"
                "Reply with the complete new contents of every file you change. Put each file in its own ```python block whose first line is "
                "`# file: <path>`. Do not write tests.")

STOP = {x for x in (tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if x is not None}
@torch.no_grad()
def generate(prompts, n, temp, max_new, bs, seed):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to("cuda:0"); torch.manual_seed(seed + i)
        kw = dict(do_sample=True, temperature=temp, top_p=0.9) if temp > 0 else dict(do_sample=False)
        g = model.generate(**enc, max_new_tokens=max_new, num_return_sequences=n, pad_token_id=tok.eos_token_id, **kw)
        L = enc["input_ids"].shape[1]
        for j, seq in enumerate(g):
            ids = seq[L:].tolist(); cut = [k for k, v in enumerate(ids) if v in STOP]; new = ids[:cut[0]] if cut else ids
            outs.append(dict(prompt_idx=i + j // n, text=tok.decode(new, skip_special_tokens=True), out_tokens=int(len(new)),
                             in_tokens=int(enc["attention_mask"][j // n].sum())))
        print(f"  gen {min(i + bs, len(prompts))}/{len(prompts)}  {time.time() - t_all:.0f}s", flush=True)
    return outs

# ---- 1. LLM-written context files (/init analogue), greedy, one per repo
gen = generate([chat(INIT + repo_text(r["files"])) for r in R], 1, 0, 800, 6, 0)
LLMCTX = {}
for r, g in zip(R, gen):
    t = g["text"].strip(); m = re.search(r"```(?:markdown|md)?\n(.*?)```", t, re.S)
    LLMCTX[r["name"]] = (m.group(1) if m and len(m.group(1)) > 50 else t).strip()
res["ctx_files"] = {r["name"]: dict(llm=LLMCTX[r["name"]], dev=r["dev"],
                                    llm_words=len(LLMCTX[r["name"]].split()), dev_words=len(r["dev"].split()),
                                    llm_tokens=len(tok(LLMCTX[r["name"]])["input_ids"]), dev_tokens=len(tok(r["dev"])["input_ids"]),
                                    llm_mentions_helper=any(h.rstrip("(") in LLMCTX[r["name"]] for h in HELPERS[r["name"]]),
                                    llm_has_overview=bool(re.search(r"overview|structure|layout", LLMCTX[r["name"]], re.I)),
                                    readme_words=len(r["files"]["README.md"].split())) for r in R}
print("LLM ctx words", [v["llm_words"] for v in res["ctx_files"].values()], flush=True)

# ---- 2. solve every task in every setting
jobs = []
for r in R:
    for t in r["tasks"]:
        for s, ctx in (("none", None), ("llm", LLMCTX[r["name"]]), ("dev", r["dev"])):
            jobs.append(dict(repo=r, task=t, setting=s, prompt=solve_prompt(r, ctx, t)))
random.Random(0).shuffle(jobs)
gens = generate([j["prompt"] for j in jobs], res["samples"], res["temperature"], 1000, 4 if "7B" in MODEL else 6, 1000)

BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
def apply(files, text):
    new = dict(files)
    for b in BLOCK.findall(text):
        m = re.match(r"\s*#\s*file:\s*([\w./-]+)\s*\n", b)
        if not m: continue
        p = m.group(1).lstrip("./")
        if "/" in p or ".." in p or not p.endswith(".py") or p.startswith("test"): continue
        new[p] = b[m.end():]
    return new
def grade(files, tests):
    d = pathlib.Path(tempfile.mkdtemp())
    for k, v in files.items(): (d / k).write_text(v, encoding="utf-8")
    (d / "_hidden.py").write_text(tests, encoding="utf-8"); (d / "_runner.py").write_text(RUNNER, encoding="utf-8")
    try:
        o = subprocess.run([sys.executable, "_runner.py", "_hidden.py"], cwd=d, capture_output=True, text=True, timeout=20).stdout
        line = [l for l in o.splitlines() if l.startswith("RESULT ")]; r = json.loads(line[-1][7:]) if line else {}
    except subprocess.TimeoutExpired:
        r = {}
    return bool(r) and all(r.values())

rows = []
for g in gens:
    j = jobs[g["prompt_idx"]]; r, t = j["repo"], j["task"]
    patched = apply(r["files"], g["text"]); changed = {k: v for k, v in patched.items() if r["files"].get(k) != v}
    code = "\n".join(changed.values())
    rows.append(dict(task=t["id"], repo=r["name"], type=t["type"], setting=j["setting"], ok=grade(patched, t["tests"]),
                     in_tokens=g["in_tokens"], out_tokens=g["out_tokens"], changed=sorted(changed),
                     uses_helper=any(h in code for h in HELPERS[r["name"]]), runs_tests_cmd="unittest" in g["text"],
                     text=g["text"] if t["id"] in ("invoicing_conv", "inventory_conv") else None))
res["rows"] = rows

# ---- 3. summaries: success per setting and task type (mean over tasks of per-task pass rate), paired bootstrap over tasks
def rate(sel):
    by = {}
    for x in sel: by.setdefault(x["task"], []).append(x["ok"])
    v = np.array([np.mean(b) for b in by.values()]); return v
summ = {}
for typ in ("all", "plain", "convention"):
    sel = [x for x in rows if typ == "all" or x["type"] == typ]; d = {}
    for s in ("none", "llm", "dev"):
        v = rate([x for x in sel if x["setting"] == s]); ss = [x for x in sel if x["setting"] == s]
        d[s] = dict(rate=round(100 * v.mean(), 1), se=round(100 * v.std(ddof=1) / np.sqrt(len(v)), 1), n_tasks=len(v),
                    in_tokens=round(float(np.mean([x["in_tokens"] for x in ss])), 1), out_tokens=round(float(np.mean([x["out_tokens"] for x in ss])), 1),
                    uses_helper=round(100 * float(np.mean([x["uses_helper"] for x in ss])), 1))
    rng = np.random.default_rng(0)
    for a, b in (("none", "llm"), ("none", "dev"), ("llm", "dev")):
        va = rate([x for x in sel if x["setting"] == a]); vb = rate([x for x in sel if x["setting"] == b]); diff = vb - va
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)]
        d[f"{a}_vs_{b}"] = dict(diff=round(100 * diff.mean(), 1), ci=[round(100 * np.percentile(boots, 2.5), 1), round(100 * np.percentile(boots, 97.5), 1)],
                                p_two_sided=round(float(2 * min(np.mean(np.array(boots) <= 0), np.mean(np.array(boots) >= 0))), 3))
    summ[typ] = d
for s in ("none", "llm", "dev"):
    ss = [x for x in rows if x["setting"] == s]; summ["all"][s]["tokens_total"] = round(float(np.mean([x["in_tokens"] + x["out_tokens"] for x in ss])), 1)
base = summ["all"]["none"]["tokens_total"]
for s in ("llm", "dev"): summ["all"][s]["cost_vs_none_pct"] = round(100 * (summ["all"][s]["tokens_total"] / base - 1), 1)
res["summary"] = summ
res["per_task"] = {t["id"]: {s: round(100 * float(np.mean([x["ok"] for x in rows if x["task"] == t["id"] and x["setting"] == s])), 0) for s in ("none", "llm", "dev")}
                   for r in R for t in r["tasks"]}
res["secs"] = round(time.time() - t_all, 1)
print("SUMMARY", json.dumps({k: {s: v[s]["rate"] for s in ("none", "llm", "dev")} for k, v in summ.items()}), flush=True)
print("COST", summ["all"]["llm"]["cost_vs_none_pct"], summ["all"]["dev"]["cost_vs_none_pct"], flush=True)
(out / "result.json").write_text(json.dumps(res))
api = HfApi(token=os.environ["HF_TOKEN"]); api.upload_folder(folder_path="out", repo_id="YOUR_HF_USERNAME/YOUR_PRIVATE_REPO", repo_type="model", path_in_repo="agentsmd/exp1")
pathlib.Path("sim").mkdir(exist_ok=True); pathlib.Path("sim/result.json").write_text(json.dumps(res)); pathlib.Path("script").mkdir(exist_ok=True)
del model; torch.cuda.empty_cache()
print("UPLOADED_EXP", res["secs"], "s", flush=True)
