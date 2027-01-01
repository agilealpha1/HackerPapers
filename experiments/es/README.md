# Evidence: Evolution Strategies at Scale (arXiv 2509.24372) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/es.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `results/log_lr0.json` | Raw JSON experiment output |
| `results/log_lr2.json` | Raw JSON experiment output |
| `results/log_lr3.json` | Raw JSON experiment output |
| `results/log_main.json` | Raw JSON experiment output |
| `results/log_main2.json` | Raw JSON experiment output |
| `results/log_main3.json` | Raw JSON experiment output |
| `results/log_n10.json` | Raw JSON experiment output |
| `results/log_n120.json` | Raw JSON experiment output |
| `results/log_shuf.json` | Raw JSON experiment output |
| `results/noise.json` | Raw JSON experiment output |
| `results/post.json` | Raw JSON experiment output |
| `results/v1.json` | Raw JSON experiment output |

## Our own tests (Qwen2.5-0.5B-Instruct, 494 million weights)
Puzzle: use three numbers from 1 to 50 once each and reach a target from 1 to 200. 200 training puzzles, 1,000 other puzzles for testing, most likely answer. A right answer earns 1, the right form 0.1. ES ran on an RTX 3070 Ti Laptop, GRPO on a Colab A100.

| Test | Right on 1,000 new puzzles |
|---|---|
| Before training | 0.2% |
| ES, 30 copies, round 5 / 40 / 100 | 19.1% / 24.4% / 26.1% |
| ES, scores mixed up between copies, round 40 | 1.1% |
| Best single formula of all with + − × ÷ | 21.4% |
| ES, three runs, round 40 | 24.4%, 24.1%, 23.5%, average 24.0% |
| GRPO, three runs, same number of answers | 30.1%, 32.3%, 35.1%, average 32.5% |
| GRPO learning rate 1e-6, 3e-6, 1e-5, 3e-5, 20 rounds | 32.5%, 17.9%, 17.9%, 0% |
| ES learning rate 0.00015, 0.0005, 0.0015, 0.005, 20 rounds | 18.6%, 21.3%, 24.1%, 16.8% |
| 240,000 answers split over 10, 30, 120 copies | 26.9%, 24.4%, 20.8% |
| Random changes of size 0.002 on the trained model, six times | ES 13.9%, GRPO 27.3% on average |

- Rebuild: 3,000 seeds and 3,000 scores (4 bytes each, 24 KB) and the original model give the trained model back. 290 of 290 weight tables are identical in the 2-byte form that answers the puzzles. This needs the same random generator and the same kind of GPU.
- First try: 32.5% of the first test puzzles could be solved by adding all three numbers. The model stopped at 33%, and 974 of its 1,000 answers just added the numbers. It wrote things like 9 + 37 + 49 = 21. We then made five kinds of puzzles, equally common.
- Peak GPU memory: ES 4.1 GB, GRPO 13.0 GB. Our GRPO code is simple: weights and optimizer in 4-byte numbers, no memory tricks.
- Knowledge check, 40 capitals: 40 right after ES with the paper's setting, 8 after ES with a learning rate ten times larger. We did not run this check on the untouched model or on GRPO.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
