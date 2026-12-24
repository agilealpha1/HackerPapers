# On the Measure of Intelligence (Chollet 2019) — Public Experiments

Reproducible code and raw JSON outputs for our independent ARC-AGI-1 experiments featured in the HackerPapers video:
- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/measure-intelligence.html
- **Paper**: François Chollet, *"On the Measure of Intelligence"* (2019) — https://arxiv.org/abs/1911.01547
- **Dataset**: https://github.com/fchollet/ARC-AGI (400 public training + 400 public evaluation tasks)

## Contents

| File | Description |
| :--- | :--- |
| `dsl_search.py` | Brute-force search over 23 hand-written grid operations + learned color swap (chains up to length 3, 3 tries per task). |
| `colab_llm.py` | Zero-shot greedy evaluation of `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` on ARC-AGI-1 (`bfloat16` on L4, 1 try per task, `CTX=8000`). |
| `results/dsl.json` | Raw per-task results from `dsl_search.py` (**42/400** training, **6/400** evaluation). |
| `results/llm.json` | Raw per-task model outputs and exact-match scores from `colab_llm.py` (Qwen2.5-7B: **16/400** training, **5/400** evaluation; Qwen2.5-1.5B: **5/400** training, **2/400** evaluation). |

## Quick Reproduction

```bash
# 1. Brute-force DSL search (CPU)
python dsl_search.py

# 2. Open-model ARC evaluation (GPU / Colab L4, set HF_TOKEN if uploading checkpoints)
export HF_TOKEN="your_token_here"
python colab_llm.py
```

> **Note**: These are our own independent baselines (labeled *"our own test, not from the paper"* in the video), not results reported in Chollet (2019).
