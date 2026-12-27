# Evidence — Coconut (Hao et al. 2024, arXiv 2412.06769v4) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/coconut.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_coconut.py` | Experiment / simulation script |
| `colab_gpt2.py` | Experiment / simulation script |
| `coconut_exp.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |

## OUR TEST (not from the paper)

Code: scripts/prosqa_gen.py (puzzle generator after App. A, Algorithm 1), scripts/coconut_exp.py (training/eval), scripts/summarize.py → sim/result.json.
Raw runs: sim/runs_gpt2/run_*.json. Logs: sim/gpt2_exp.log, sim/gpt2_mix.log.

**Setup.** Pre-trained GPT-2 (124M, openai-community/gpt2) as in the paper; puzzle symbols mapped to single GPT-2 tokens (concepts → common words, entities → first names); `<bot>`, `<eot>`, `<pause>` added as new embeddings. lr 1e-4, effective batch 128 (micro-batches of 16), fp16, AdamW reset at each stage, best validation checkpoint in the last 4 epochs. Schedule 6 stages × 2 epochs + 4 epochs in the last stage = 16 epochs of 6,000 fresh questions each (a 300,000-question pool), **about a third of the paper's 50 epochs × 17,886**. 300 validation / 500 test questions from separate seeds. One run (seed 0) per method. RTX 3070 Ti Laptop GPU, about 2.9 h of training in total (5 runs).

**Simplifications.** Outputs are scored over the puzzle's 98 symbols, not the full GPT-2 vocabulary. Our generator gives 23.4 nodes, 31.1 edges, shortest path 3.4 (paper: 23.0 / 36.0 / 3.8). "Coconut w/o curriculum" was not run (more than 2 h on our GPU); the paper's 76.1% is quoted instead.

| method | test accuracy (500) | tokens per answer |
|---|---|---|
| chain of thought | 70.4% | 14.0 |
| answer directly (No-CoT) | 72.2% | 3 |
| Coconut | 72.2% | 9 (incl. 6 thoughts) |
| pause tokens, same schedule | 73.0% | 9 |
| Coconut + 30% earlier-stage data in the last stage | 72.2% | 9 |

At 500 questions one standard error is about 2 points, so all four main methods are tied. **The paper's ProsQA gap (97.0 vs 77.5) did not reproduce at our budget.**

**What did reproduce (ch8 S03).** Same trained model (the mixed-data variant, as the paper does for its analysis), number of continuous thoughts set by hand at test time (Fig. 3 analogue): k = 0…6 → 53.0%, 52.8%, 52.4%, 71.2%, 71.8%, 72.0%, 72.2%. Accuracy jumps between 2 and 3 thoughts and is flat from 4 on.

**Probe not used.** The Fig. 5 style probe (probability of each frontier node as the first word after k thoughts) gave little signal: after the thoughts our model mostly restarts the chain from the subject, so frontier nodes held only 5–11% of the probability.

**v1 (discarded, kept in sim/runs_v1).** A 6-layer transformer trained from scratch on one fixed set of 17,886 questions memorised the training set; every method scored 33–51% on test (chance 50%). This led to the GPT-2 version.

**Bug found and handled.** GPT-2 has no separate pad token, so `<pad>` and `<eos>` share one id and greedy decoding did not stop; accuracy (first token after `###`) is unaffected, tokens per answer are recounted from stored samples to the first `<eos>`/`<pad>` (summarize.py `ntok_of`).

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
