# Evidence: Playing Atari with Deep Reinforcement Learning (DeepMind, December 2013) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/atari.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `dqn_exp.py` | Experiment / simulation script |
| `results/replays.json` | Raw JSON experiment output |
| `results/values.json` | Raw JSON experiment output |

## Our own test (scripts/dqn_exp.py, sim/run1, sim/run2)
A 40 x 40 pixel brick game, the paper's network shape, 400,000 steps, memory of 60,000 steps, four runs for each setting. Score = mean of 100 games for each run, with 1 random button press in 20.

| Setting | Mean | Four runs |
|---|---|---|
| 2013 recipe, first batch | 12.2 | 13.3, 12.7, 14.4, 8.5 |
| 2013 recipe, second batch | 12.2 | 11.5, 13.7, 12.5, 11.2 |
| Learns from the newest 32 steps only | 0.4 | 0.4, 0.3, 0.4, 0.5 |
| Small memory (1,000 steps) | 2.4 | 1.9, 1.6, 2.7, 3.2 |
| One screen instead of four | 10.8 | 12.1, 11.9, 11.5, 7.8 |
| Frozen copy only | 12.8 | 9.8, 12.8, 13.7, 15.0 |
| Smaller steps only | 17.1 | 11.0, 21.8, 16.5, 19.1 |
| Both | 21.5 | 17.4, 23.3, 21.2, 24.2 |
| Both, one screen | 18.4 | 20.5, 18.8, 15.1, 19.1 |
| Both, newest 32 steps only | 2.9 | 3.8, 2.2, 4.8, 0.9 |
| Random buttons / follow the ball | 0.2 / 23.3 | 400 games each |

- Peak of the 2013 recipe: 27.4 at 70,000 steps (first batch), 22.4 at 40,000 (second batch).
- Promised vs real at 30,000 steps (discounted the same way): 159.5 vs 2.4. With the frozen copy: 1.0 vs 2.8. Late in training the frozen copy still promises too much: 6.5 vs 3.0.
- Value around a brick hit (sim/values.json, 1,802 hits, one agent with both changes, 100,000 steps): 3.6, 4.0, 3.4.
- Opening: one recorded game of 23 points; that agent averages 25.6 over 64 games.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
