# Evidence: A Few Useful Things to Know About Machine Learning — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/usefulthings.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `results/dims.json` | Raw JSON experiment output |
| `results/luck.json` | Raw JSON experiment output |
| `results/lunch.json` | Raw JSON experiment output |
| `results/rings.json` | Raw JSON experiment output |
| `results/vis.json` | Raw JSON experiment output |
| `results/words.json` | Raw JSON experiment output |

## Our own tests (scripts/, sim/)
**Lucky funds (luck.py).** One seeded random run: 1,000, 509, 255, 119, 61, 28, 14, 6, 4, 2, 1. We chose a run that ends with exactly one winner. The chance that at least one fund wins all ten years is 62.4%; in the other runs nobody does. The same fund won 5 of its next 10 years. Over 1,000 such winners the average is 5.06.

**Best of 1,000 guessers (luck.py).** 100 yes-or-no questions, 1,000 repeats. Winner: 66.2 on average, 64 to 69 in most runs. Same winner on a new exam: 49.9.

**Every rule (lunch.py).** All 65,536 rules on four switches, 12 settings shown, 4 hidden. Always yes, most common answer, most similar setting: exactly 50% each. On the 68 rules that depend on one or two switches: 50%, 63% and 80%.

**Useless clues (dims.py).** Answer = clue 1 and clue 2. Nearest neighbor. The score counts yes and no equally, because only a quarter of the answers are yes.

| Clues | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| 1,000 examples | 100% | 100% | 95% | 80% | 68% | 62% |
| 10,000 examples | 100% | 100% | 100% | 87% | 72% | 65% |

- **A difference from the paper.** It says the result is effectively random. In our test it stays somewhat above guessing. The film shows both.

**Orange peel.** Share = 1 − 0.95 to the power of the dimensions: 14%, 40%, 92%, 99.4% for 3, 10, 50 and 100.

**One straight cut (rings.py).** 400 dots to learn from, 4,000 to test, 20 repeats: 52.8% without the distance, 100% with it. The groups have a gap between them, which makes 100% possible. We chose the distance because we knew the shape. That is the point of the lesson.

**Next word (words.py).** Wikipedia text (text8), 20,000 test places, first guess counted. Both programs count words.

| Words read | 10,000 | 100,000 | 1 million | 4 million | 16 million |
|---|---|---|---|---|---|
| Dumb (one word back) | 8.7% | 11.9% | 14.3% | 15.2% | 15.6% |
| Clever (up to three back) | 8.8% | 12.0% | 15.4% | not run | not run |

- The comparison depends on the amounts chosen. With equal data the clever one is level or ahead.

**Trees (rings.py).** 64 yes-or-no facts, hidden if-then rules, 12 made-up tasks, 1,000 examples. One full tree: 64%. Votes of 1, 3, 11, 31, 101 simpler trees: 58, 62, 66, 69, 71%. The 101 votes beat the single tree in 12 of 12 tasks. The grid in chapter 7 is one task with 15 trees and 24 questions, a small sample.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
