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

Setup: torchvision VGG-19 (IMAGENET1K_V1), max pooling swapped for average pooling as in the paper (p. 9), features taken after ReLU, images 384 px wide, L-BFGS 1,000 iterations from white noise (our choice: the paper names no optimiser). torchvision's VGG takes std-normalised input, so its responses are about 57× smaller than the caffe model's on 0–255 pixels; we multiply responses by 255 × 0.224 = 57.1 so α/β means what it means in the paper. Photo: Tuebingen_Neckarfront.jpg (Andreas Praefcke, CC BY 3.0); paintings from Wikimedia Commons, public domain (Starry Night, The Scream, Kandinsky Composition VII). The Turner image did not load and is not used.

| Test | Result | Shown in |
|---|---|---|
| Content reconstruction, pixel RMSE (% of range) | conv1_1 0.0%, conv2_1 11.6%, conv3_1 16.1%, conv4_1 31.0%, conv5_1 40.6% | ch3 S03, ch7 S01 |
| Style reconstruction, layer sets 1…5 | textures with no scene; structures grow as layers are added (1,023–1,038 evaluations each) | ch5 |
| α/β sweep 1e-5 … 1e-1 (Starry Night) | α/β 1e-5: Starry Night swirls over the town (content loss 4.3e8, style 1.6e3); 1e-1: the photo, lightly tinted (content 5.9e5, style 1.2e5) | ch6 S03 |
| Quadrant swap vs a different painting | content distance (conv4_2) 124% of the painting's; style distance (Gram) 3.5% | ch7 S02 |
| Mix at α/β = 1e-3 | 1,000 iterations, 45.4 s (all mixes 45.2–45.6 s) | ch7 S03 |
| Max pooling instead of average (α/β 1e-3) | content loss 2.4e9 with max pooling vs 1.1e7 with average pooling, same settings | not shown |

Caveats:
- A first run (torchvision feature scale, 300 iterations) gave near-identical grainy images at every α/β; the blind review caught it. With the caffe-scale fix and 1,000 iterations the sweep runs from texture to photo as in Fig. 3. The conv5_1 reconstruction is still rough, as in the paper's Fig. 1e.
- The narration rounds the style distance (3.5%) to "four percent" and the conv5_1 error (40.6%) to "forty one percent".
- Our sweep and swap test use one photo and one seed; the quadrant swap is our test of the separability claim, not the paper's.
- Our losses use torchvision's VGG-19 weights, not the caffe model the paper used.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
