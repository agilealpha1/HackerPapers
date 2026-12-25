# Evidence — A Neural Algorithm of Artistic Style (Gatys, Ecker, Bethge 2015, arXiv 1508.06576v2) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/neuralstyle.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_combined.py` | Experiment / simulation script |
| `colab_style_src.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |

## Our own test (not from the paper)
Code: `scripts/_colab_style_src.py` (inside `scripts/_colab_combined.py`), Tesla T4 on Google Colab, raw output `sim/result.json`, images `openfilm/media/ns/`.

Setup: torchvision VGG-19 (IMAGENET1K_V1), max pooling swapped for average pooling as in the paper (p. 9), features taken after ReLU, images 384 px wide, L-BFGS 300 iterations from white noise (our choice: the paper names no optimiser). Photo: Tuebingen_Neckarfront.jpg (Andreas Praefcke, CC BY 3.0); paintings from Wikimedia Commons, public domain (Starry Night, The Scream, Kandinsky Composition VII). The Turner image did not load and is not used.

| Test | Result | Shown in |
|---|---|---|
| Content reconstruction, pixel RMSE (% of range) | conv1_1 0.0%, conv2_1 13.1%, conv3_1 20.6%, conv4_1 32.8%, conv5_1 39.5% | ch3 S03, ch7 S01 |
| Style reconstruction, layer sets 1…5 | textures with no scene; final style losses 6.3e-5 … 3.7e-5 | ch5 |
| α/β sweep 1e-5 … 1e-1 (Starry Night) | content loss 7.5e2 → 2.1e3, style loss 1.2e-2 → 6.0e-1 | ch6 S03 |
| Quadrant swap vs a different painting | content distance (conv4_2) 124% of the painting's; style distance (Gram) 3.5% | ch7 S02 |
| Mix at α/β = 1e-3 | 300 iterations, 12.5 s (all runs 12.3–13.2 s) | ch7 S03 |
| Max pooling instead of average (α/β 1e-3) | content loss 61,000 vs 1,570 with average pooling | not shown |

Caveats:
- 300 iterations from white noise still leave visible grain; the paper's figures probably ran longer, but it does not say. The page says "still grainy".
- The narration rounds the style distance (3.5%) to "four percent".
- Our sweep and swap test use one photo and one seed; the quadrant swap is our test of the separability claim, not the paper's.
- Our losses use torchvision's VGG-19 weights, not the caffe model the paper used.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
