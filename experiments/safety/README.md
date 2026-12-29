# Evidence: Concrete Problems in AI Safety (arXiv 1606.06565) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/safety.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `safety_exp.py` | Experiment / simulation script |
| `results/t1.json` | Raw JSON experiment output |
| `results/t2.json` | Raw JSON experiment output |
| `results/t3.json` | Raw JSON experiment output |
| `results/t4.json` | Raw JSON experiment output |
| `results/t5.json` | Raw JSON experiment output |

## Our own tests (scripts/safety_exp.py, CPU, seeds fixed; summary: scripts/report.py)
| Test | Setup | Result |
|---|---|---|
| T1 side effects | exact planner (not learned), 400 random 7x7 offices, 10 vases, step cost 0.02 | 543 vases broken; 25 at penalty 0.2 with 400/400 cleaned; 0 broken from 0.5 (376 cleaned); 0 cleaned from 0.9 |
| T2 reward hacking | tabular Q-learning, 4x4 room, 3 bins, 3,000 runs, 10 seeds per reward | per mess cleaned: 18 tip-overs in 40 steps in 10/10; per mess seen: eyes closed in 10/10, 2.7 of 3 messes left on average; per real mess: 0 left in 10/10 |
| T3 oversight | tabular Q-learning, 5x5 office, 20 seeds, tested every 100 attempts | first test point at 99%: 200 attempts (all checked), 1,700 (1 in 10 + learned reward), 2,100 (1 in 10 only) |
| T4 exploration | Q-learning, 100 offices 6x6, 5 outlets, 500 runs; simulator misses 86 of 500 outlets | 6,276 real accidents; 4,748 with simulator pre-training only; 1,044 when known outlets are also forbidden; 0 in the 38 offices with none missed |
| T5 shift | 64-unit numpy network, 3,000 rendered digits, 10 seeds | 99.8% right on office signs; 14% right and 74% average confidence at the harshest level; distance flag: 5% of office signs, 100% of factory signs |

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
