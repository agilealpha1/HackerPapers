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

## Key Findings

1. **Developer-Prior Cliff (`42/400` train → `6/400` eval)**: Our 23 hand-written grid operations solve 10.5% of public training tasks but drop to 1.5% on public evaluation tasks, illustrating Chollet's core distinction between *developer-aware skill* and *generalization*.
2. **Small Open LLMs Hit a Wall on Raw Text Grids — Yet Complement Search**: `Qwen2.5-7B-Instruct` solves only **5/400** evaluation tasks with one greedy try (`1.5B`: **2/400**). Notably, 7B solved the video's opening hook task (`3bd67248`, training set) which our DSL search failed to solve—showing near-zero overlap between the two approaches.
3. **Context & Format Ceiling**: 1 training task and 4 evaluation tasks exceeded the `8,000`-token text-grid prompt limit and could not be queried.

## Restrictions & Caveats

- **Potential Data Contamination**: Public ARC-AGI-1 tasks have been on GitHub since 2019; 2024 models (Qwen2.5) may have seen training tasks during pretraining, so training-set scores (`16/400`) are **not** evidence of reasoning.
- **Lower-Bound (Floor) Evaluation**: Unlike the 3-try DSL search, the LLM baseline used **1 greedy try**, zero-shot text grids, no chain-of-thought, and no test-time search.
- **Confounding Split Difficulty**: The `42 → 6` drop in DSL search is consistent with overfitting to developer priors, but does not by itself rule out the evaluation split being intrinsically harder.

## Open Ideas & Next Steps

- **Neuro-Symbolic Program Synthesis**: Since raw-grid LLM outputs and fixed-DSL brute-force search solve disjoint subsets, having an LLM synthesize Python/DSL candidate programs and verify them against the 3 demonstration pairs (test-time compute / search) is the natural next step.
- **Visual + Multi-Try Baselines**: Comparing vision-language encoders and 3-try temperature/majority voting against this 1-try text-only floor.

## Quick Reproduction

```bash
# 1. Brute-force DSL search (CPU)
python dsl_search.py

# 2. Open-model ARC evaluation (GPU / Colab L4, set HF_TOKEN if uploading checkpoints)
export HF_TOKEN="your_token_here"
python colab_llm.py
```

> **Note**: These are our own independent baselines (labeled *"our own test, not from the paper"* in the video), not results reported in Chollet (2019).
