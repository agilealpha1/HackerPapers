# Evidence — Orca (stablyai/orca) explainer — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/orca-fleet.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `orca_exp.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |
| `results/summary.json` | Raw JSON experiment output |
| `results/trace.json` | Raw JSON experiment output |

## Our own test (scripts/orca_exp.py, sim/result.json, sim/summary.json, sim/trace.json)
Real git 2.56.1 on Windows 11, Python unittest, 4 scripted agents as threads (no LLM; random sleeps stand in for thinking), 20 trials per setup.
| Number | Value |
|---|---|
| Shared folder: test runs failed by another agent's edit | 85 / 160 |
| Shared folder: trials with a commit holding another agent's files | 20 / 20 |
| Shared folder: trials where CHANGELOG lost a line | 15 / 20 |
| Trials that ended correct: shared / worktree / sequential | 5 / 20 · 20 / 20 · 20 / 20 |
| Worktree merge conflicts | 60 in 20 trials (3 per trial), all in CHANGELOG.md |
| Mean wall time per trial: parallel (shared or worktree) / sequential | 1.73 s / 6.07 s |
| New workspace, worktree vs clone (1k / 5k / 20k files) | 0.28 vs 0.73 s · 0.94 vs 1.36 s · 3.30 vs 4.94 s (one run each) |
| ch2 and ch4 replays | real event times of trial 0 (shared) and trial 0 (worktree) from `--trace` |

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
