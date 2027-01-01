# Evidence: Miles v0.1, Production-Level Post-Training (arXiv 2609.08368) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/miles.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `queue_sim.py` | Experiment / simulation script |
| `results/fig5.json` | Raw JSON experiment output |
| `results/queue.json` | Raw JSON experiment output |
| `results/replay_stats.json` | Raw JSON experiment output |
| `results/rl.json` | Raw JSON experiment output |
| `results/sessions.json` | Raw JSON experiment output |

## Our own tests
We did not run Miles. We rebuilt four of its ideas. Hardware: laptop RTX 3070 Ti 8 GB with llama.cpp, and one Colab T4 for the small training run.

| Test | Result |
|---|---|
| Queue simulation, 64 places, 40 seeds, real answer lengths (56 to 388 tokens) | busy 34% (take turns), 79% (refill by group), 95% (refill at once); 2.3 and 2.8 times as many lessons |
| Tool sessions, Qwen3-VL-4B 8-bit, 24 tasks x 8 tries | tokens differ after text round trip in 18 of 192 with the text untouched, 19 with a careful harness, 82 with blank space trimmed |
| Expert choices, Qwen3-VL-30B-A3B 2-bit, 24 answers, 3,840 tokens, 48 layers | 22.8% of choices (sets of 8) changed, which is 3.4% of single experts; 99.6% of tokens touched in at least one layer |
| Replaying the recorded choices | mean gap in log-probability 0.0299 to 0.0205, -32% (95% range 28 to 35%), better in 22 of 24 answers |
| Same, when writing used 16-bit memory | 19.1% changed, -28% |
| Controls | scoring twice 0, replaying its own choices 0, wrong experts 7.7 |
| Small training run, Qwen2.5-0.5B, short sums, learning rate 1e-6, 24 steps, 64 answers per step | sums solved 9% (first three steps) to 77% (last three); 1.0 to 1.7% of 16-bit weights changed per step; packed difference 1.4 to 2.2% of a full copy, above 2% in 2 of 24 steps |

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
