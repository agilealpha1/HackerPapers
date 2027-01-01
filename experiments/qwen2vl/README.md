# Evidence: Qwen2-VL (arXiv 2409.12191) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/qwen2vl.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `exp2_tail.py` | Experiment / simulation script |
| `qwen2vl_exp.py` | Experiment / simulation script |
| `qwen2vl_exp2.py` | Experiment / simulation script |
| `results/box.json` | Raw JSON experiment output |
| `results/box2.json` | Raw JSON experiment output |
| `results/check.json` | Raw JSON experiment output |
| `results/dir.json` | Raw JSON experiment output |
| `results/dir2.json` | Raw JSON experiment output |
| `results/grid.json` | Raw JSON experiment output |
| `results/ocr.json` | Raw JSON experiment output |
| `results/shape.json` | Raw JSON experiment output |
| `results/time.json` | Raw JSON experiment output |
| `results/time2.json` | Raw JSON experiment output |
| `results/zoom.json` | Raw JSON experiment output |

## Our own tests (Qwen2-VL-2B-Instruct, one Colab T4, transformers 5.27.1, most likely answer)

| Test | Result |
|---|---|
| OCRBench, 500 pictures (every second one), answer must contain the right text | own size with at least 100 tiles 81.4% (737 tiles on average), plain own size 77.4% (705), 64 tiles 53.6%, 256 72.2%, 576 77.0%, 1,600 77.6% |
| Own size (at least 100) minus 1,600 tiles | 3.8 points, 95% range 1.0 to 6.4 |
| 157 tiny pictures (under 30 tiles) | 80.9% against 65.6% at 1,600 tiles |
| 60 very large pictures (over 1,500 tiles) | 80.0% against 15.0% at 64 tiles |
| 40 long pages, 1:8, one code each | own size (800 tiles) 40, square with 256 tiles 36, square with 784 tiles 38, own shape with about 256 tiles 38, square with 64 tiles 0 |
| 40 pages with 8-pixel letters | 27 at 1x, 38 at 3x, 39 at 6x, 38 at 8x |
| Boxes, 60 pictures, center within 8% of the picture | language part mirrored or all equal 60 right; vision part mirrored: 50 at the mirror image |
| Left, right, above, below, 200 questions | normal 176, language part mirrored 176, vision part mirrored 94 |
| Which circle came first or last, 400 questions, two choices | normal 80.8% (95% range 76.8 to 84.5), time numbers all equal 71.0%, backwards 62.0%, one plain count 53.8% |

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
