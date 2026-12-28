# MuZero explainer — evidence — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/muzero.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `claude_write_permission_test.py` | Experiment / simulation script |
| `muzero_exp.py` | Experiment / simulation script |
| `results/quick.json` | Raw JSON experiment output |
| `results/result.json` | Raw JSON experiment output |
| `results/table_s1.json` | Raw JSON experiment output |
| `results/tree_s32.json` | Raw JSON experiment output |
| `results/tree_s32_64.json` | Raw JSON experiment output |
| `results/tree_s8_test.json` | Raw JSON experiment output |

## Our own test (labelled "OUR OWN TEST · not from the paper" everywhere)

Code: scripts/muzero_exp.py (training + evaluation), scripts/tree_dump.py (one real search). Hardware: one RTX 3070 Ti Laptop GPU. One run per setting, no seeds averaged.

Setup: 7×7 maze with one fixed wall layout, random start and goal (shortest path 3–10), observation = 3 planes (walls, agent, goal), 4 moves, reward +1 at the goal, max 40 steps, γ = 0.9. The agent is never told what a move does. Conv-residual h, g, f (App. F style, much smaller), K = 5, n-step 10, pUCT c1 1.25 / c2 19652, min–max normalized Q (App. B), Dirichlet 0.3 / 0.25 at the root. 400 rounds × 128 self-play games, Adam 1e-3. 500 fixed test mazes.

| Result | Value |
|---|---|
| A. 8-sim-trained net, search in its learned model, 64 sims | 63.0% solved |
| A. same net, search with the real maze rules (AlphaZero-style), 64 sims | 64.8% |
| A. learned model, 1 simulation (policy only) | 60.6% |
| B. final success, trained with 2 / 8 / 32 sims (eval at 8 sims, first 200 test mazes) | 7.5% / 60.5% / 98.5% |
| ch5 tree | one 32-sim search by the 32-sim-trained net on the first test maze with optimal path 7–9: 33 nodes, depth 9; greedy play reached the goal in 9 moves = optimal |

Data: sim/result.json, sim/tree_s32.json, logs sim/local_s*.log, sim/local_eval.log.

### Simplifications and caveats (said in the EVIDENCE, not hidden)
- One fixed wall layout. Random layouts with an MLP did not learn, so we switched to a conv net and fixed the layout. The model still has to learn walls from experience.
- γ = 0.9 instead of 0.997. Without it, the search ignored values early in training.
- pUCT uses sqrt(N_parent + 1) and a 1e-6 random tie-break. Without these, the untrained net collapsed to action 0 because all scores tied at N = 0.
- Removing min–max normalization stopped learning; it was restored.
- One run per setting: differences of a few points (63.0 vs 64.8) are within run-to-run noise we did not measure.
- The trend in B matches the direction of Fig. 3D. It is not a reproduction of its numbers.
- Colab G4/A100 were refused for over an hour, so everything ran on the local laptop GPU.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
