# Evidence: Qwen3-VL-30B-A3B (arXiv 2511.21631) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/qwen3vl.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_exp.py` | Experiment / simulation script |
| `make_tests.py` | Experiment / simulation script |
| `qwen_exp.py` | Experiment / simulation script |
| `results/countbench_dense4.json` | Raw JSON experiment output |
| `results/countbench_moe30.json` | Raw JSON experiment output |
| `results/hero_data.json` | Raw JSON experiment output |
| `results/kinds.json` | Raw JSON experiment output |
| `results/local_dense4.json` | Raw JSON experiment output |
| `results/local_dense4_base.json` | Raw JSON experiment output |
| `results/local_moe30.json` | Raw JSON experiment output |
| `results/local_moe30_base.json` | Raw JSON experiment output |
| `results/route_stats.json` | Raw JSON experiment output |
| `results/switch.json` | Raw JSON experiment output |
| `results/switch_info.json` | Raw JSON experiment output |
| `results/switch_info2.json` | Raw JSON experiment output |
| `results/tests.json` | Raw JSON experiment output |

## Our own tests
Hardware: laptop RTX 3070 Ti 8 GB, llama.cpp. 30B-A3B = 2-bit copy (UD-Q2_K_XL, 11.8 GB), experts of 29 layers in normal memory. 4B = 8-bit copy. Greedy answers, one attempt each. All pictures drawn by scripts/make_tests.py (seed 20261229).

| Test | Result |
|---|---|
| Expert use (47 of 48 layers, share of use in common) | list pictures, half vs half 96%; list picture vs same list as text 56%; list picture vs shapes picture 32%; English vs Chinese 60%; English vs code 25% |
| Busiest picture experts off, 0/8/16/24/32 per layer | 90/89/89/84/0 of 96 picture questions |
| Random experts off, same doses | 90/87/81/89/70 of 96 (one draw per dose) |
| DeepStack blocked | find a shape 24 to 5 of 24 (average overlap 0.81 to 0.32); charts 24 to 24 |
| Box around a 20 px shape, 16 pictures | both centred on the target in 16 of 16; average box width 22.8 px (30B-A3B) vs 33.9 px (4B); average overlap 0.59 vs 0.39. Counting overlap of at least 50% gives 15 vs 1, but both models sit near that line (at 40%: 16 vs 10, at 60%: 8 vs 0), so the film shows widths instead |
| Code at 8 px print | 30B-A3B 14 of 16, 4B 8 of 16 |
| Speed, 200 tokens, median of 3 | 53.3 vs 82.2 tokens per second |
| Counting, 64 pictures | above 10 shapes 0 of 32 right; "14" in 10 of 16 pictures with 17 to 24 shapes |
| CountBench (vikhyatk/CountBenchQA, 491 photos, 2 to 10 objects; prompt, settings and scorer of lmms-eval, task countbench; run with scripts/countbench.py, not with the full toolkit) | 30B-A3B 2-bit 448 of 491 = 91.2%; 4B 8-bit 433 of 491 = 88.2%. Official full models: 89.8 and 84.9 (Table 3/4; their prompt and photo set may differ) |
| 10 x 10 grid | 2 of 16 as a picture, 16 of 16 as text |
| Second of the sign, 8 clips of 16 s and 8 of 64 s | 16 of 16 with written stamps, 2 of 16 without (12 of the 14 misses off by one second) |

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
