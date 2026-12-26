# Evidence — Visualizing and Understanding Convolutional Networks (Zeiler & Fergus 2013, arXiv 1311.2901v3) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/visualizingcnn.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_combined.py` | Experiment / simulation script |
| `colab_zf_src.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |

## Our own test (not from the paper)

Code: scripts/_colab_zf_src.py (run inside scripts/_colab_combined.py). Result: sim/result.json; images in sim/hf/visualizingcnn/exp1/. GPU: Tesla T4, 29.9 s.

- Model: torchvision AlexNet IMAGENET1K_V1 (the single-GPU AlexNet variant, 64/192/384/256/256 maps). ZFNet's own weights were never released, so we probe the network the paper starts from, not the paper's model.
- Data: Imagenette (fast.ai) val, 2,000 images (seeded subset of 3,925), 10 ImageNet classes; resize short side to 256, centre crop 224. Top-1 on these: 73.8%.
- E1 deconvnet (Sec. 2.1): for layers 1–5, 4 maps each (seeded pick among the 25% most active); top 9 images by max activation; each projected with switch unpooling → ReLU → transposed filter, cropped to the unit's receptive field (11, 51, 99, 131, 163 px). Shown: of the 4 maps per layer, the 2 with the most spatial detail (mean absolute gradient of the projection sheet; a near-flat colour sheet scores lowest), 2 per layer in ch4 and the top 1 in ch7; contrast stretched per sheet (1% cutoff).
- E2 occlusion (Sec. 4.2): grey (0.5) square 56 px, stride 8 px, 22 × 22 positions. English springer: P 97.0% uncovered → 25.2% at worst; most probable label stays "English springer" at 481 of 484 positions (basset 1, Cardigan 2). Church: 95.2% → 63.7%. French horn: 99.8% → 76.3%. Strongest layer-5 map (#129) activity falls to 44.5% of uncovered at worst. Its projection on the springer image lands left of the dog (grass and chair leg), not on the face; we show that as it is in the ch1 hero.
- E3 invariance (Sec. 4 / Fig. 5 analogue): 5 images (tench, English springer, cassette player, chain saw, church), crops from a 352 px rescale. Shift down 20 px: layer-1 vector changes 108% (relative L2), layer-7 41% (mean of 5). Rotate 90°: P(true) 91% → 18% (mean of 5; per image 0.99→0.33, 0.89→0.19, 0.88→0.01, 0.99→0.36, 0.81→0.00).
- E4: AlexNet layer-1 filters (64 × 11 × 11), high-frequency share = spectral energy beyond radius 2.5 of the 11×11 DFT; high > 0.6, low < 0.2.
- Caveats: one model, one run, small image set; not ZFNet; contrast stretch is for display only.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
