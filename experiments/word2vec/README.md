# Efficient Estimation of Word Representations in Vector Space — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/word2vec.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `evaluate.py` | Experiment / simulation script |
| `extra.py` | Experiment / simulation script |
| `project.py` | Experiment / simulation script |
| `train.mjs` | Experiment / simulation script |
| `results/extra.json` | Raw JSON experiment output |
| `results/sg.json` | Raw JSON experiment output |
| `results/sg_eval.json` | Raw JSON experiment output |
| `results/visual.json` | Raw JSON experiment output |

## Our own small model (`sim/train.mjs`, `sim/evaluate.py`, `sim/project.py`, `sim/extra.py`)
Skip-gram with negative sampling (the paper uses a word tree instead), text8 (first 100 MB of cleaned English Wikipedia, 16.7M words after dropping rare ones), 71,290 words, 100 numbers, window 5, 8 passes, 222 s with 14 threads. Threads share memory, so a new run gives slightly different numbers.
- Test on the paper's questions, 30,000 most common words, 12,268 questions possible: 42.1% (semantic 39.3, syntactic 43.5).
- king − man + woman: king 0.754, queen 0.681, daughter 0.641, princess 0.635.
- paris − france + italy: bologna 0.777; rome is tenth (question words counted).
- Arrows: average similarity of male-to-female steps for 8 pairs in all 100 numbers is 0.37; random steps 0.00 ± 0.15. The flat view is built from the average of these steps, so the arrows look more parallel there than they really are. The film says "seen from this side".
- 3D replay: 27 snapshots of the real run, first three main directions between nine word groups that we chose.
- text8: http://mattmahoney.net/dc/textdata.html · questions: https://github.com/tmikolov/word2vec

Blind critic pass (48 frames, paper pages only): 15 redlines, no result number contradicted the paper. Fixed: chapter 3 now shows the true neighbors of "dog"; the older network reads the words before the target, CBOW the words around it (four drawn, merged into one average); chapter 6 draws the man to woman step and carries it to king, so the path matches the equation; "The steps lean the same way" with 0.37 vs 0.00 shown large; "200 times" is marked as CBOW, with about 30 times for skip-gram; the reason for the older network's 100 numbers is on its bar; all nine word groups are named; "58% wrong"; badge on every scene with our own data; larger source lines. Not changed: the plain title card at 0:21, and the short build-up moments.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
