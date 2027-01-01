# Evidence: A High-Bias, Low-Variance Introduction to Machine Learning for Physicists — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/biasvar.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `results/classify.json` | Raw JSON experiment output |
| `results/hero.json` | Raw JSON experiment output |
| `results/poly.json` | Raw JSON experiment output |
| `results/vis.json` | Raw JSON experiment output |

## Our own tests (scripts/, sim/)
**Eight dots (hero_data.py).** Dots = 0.5 + 2x plus noise of size 0.35. Straight line against a degree 7 curve. 5,000 draws. Typical miss on new dots: 0.30 for the line, 0.44 for the curve. The film shows one typical draw: 0.32 and 0.47. The curve was worse in 88% of the draws. Here the truth is a straight trend, which helps the line.

**Curves (poly.py).** Average squared error between 0 and 1:

| Dots | Line | Degree 3 | Degree 5 | Degree 10 |
|---|---|---|---|---|
| 100 (2,000 repeats) | 1.08 | 0.43 | 0.08 | 0.27 |
| 10,000 (200 repeats) | 1.03 | 0.35 | not shown | 0.001 |

- **A difference from the paper.** Inside the range 0 to 1, our degree 10 curve beats the line and degree 3 at 100 dots. The paper's "worst" result includes points beyond 1, where degree 10 fails badly. In our rerun its typical error there was over 26,000. The film puts this note on screen: new points also lie a little outside the old range.

**Magnets (ising.py, classify.py).** Our own simulation. The sizes of the sum match the exact solution below the turning point, and cold and random starts agree. Right answers near the turning point, in percent:

| Training pictures | One question | Network | Forest | Weighted sum |
|---|---|---|---|---|
| 10 | 90 | 65 | 51 | 55 |
| 30 | 90 | 84 | 74 | 52 |
| 100 | 91 | 92 | 91 | 52 |
| 1,000 | 92 | 95 | 94 | 58 |
| 9,000 | 93 | 95 | 93 | 55 |

- 20 random training sets at the small sizes, 3 at the large ones. With ten pictures the network ranged from 50 to 89.
- The network overtakes the one question at about 100 pictures, not at 9,000. The film's chart shows this.
- At 9,000 pictures the lead is small: 95.1 against 93.4.
- The one question uses physics knowledge. That is the point, but it is not available for every problem.
- Our network has 10 small filters. Other designs may need fewer or more pictures.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
