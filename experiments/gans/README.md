# Evidence — Generative Adversarial Nets (Goodfellow et al. 2014, arXiv 1406.2661) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/gans.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_combined.py` | Experiment / simulation script |
| `colab_gan_src.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |

## Our own test (not from the paper)

One Colab job, Tesla T4, 897 s total. Script: scripts/_colab_gan_src.py (built into scripts/_colab_combined.py). Raw output: sim/result.json and sim/hf/gans/exp1/*.png.

**E1 — Figure 1 in one dimension.** p_data = N(2, 0.5), z ~ U(−1, 1). G MLP 1-16-1 tanh, D MLP 1-32-1 tanh, SGD momentum 0.5, lr D 0.1 / G 0.003, batch 128, k = 1, non-saturating G loss, 6000 steps, snapshot every 100 steps (p_g histogram of 20,000 samples on 90 bins over [−3, 6]; D on a 181-point grid). 3 seeds:

| seed | final mean | final std | JSD (histograms) | 
|---|---|---|---|
| 0 | 2.018 | 0.471 | 0.065 |
| 1 | 1.999 | 0.506 | 0.051 |
| 2 | 1.958 | 0.536 | 0.051 |

Mean D on real data at step 6000 (seed 0): 0.51. C(G) at step 6000: −1.256 vs −log 4 = −1.386 (the gap is the histogram JSD). The tall green spike at the right edge of p_g is real: the tanh generator piles samples where it saturates.
Changed from the first attempt: a ReLU/LeakyReLU 1-32-32-1 / 1-64-64-1 setup collapsed to a point (std 0.0) on all seeds; that run was discarded and the tanh setting above was checked first in a JS reimplementation over 3 seeds.

**E2 — saturation.** D trained 400 steps against an untrained G; D rates the fakes 1.96% real. Mean |∂/∂x| reaching each of 4,096 fakes: log(1 − D) (Eq. 1) 0.263, −log D (the fix) 10.70 → ratio 40.7 ("× 41"). Full training runs with the saturating loss also converged on this toy (final JSD 0.069, 0.055, 0.060), so the video claims only the early gradient gap, not failure.

**E3 — MNIST at the authors' network sizes** (from their released code, https://github.com/goodfeli/adversarial; the paper itself states only rectifier/sigmoid G and maxout + dropout D). G 100-1200-1200-784 (ReLU, sigmoid out), z ~ U(−1, 1)^100; D maxout 240×5, 240×5, dropout 0.2 / 0.5. Trained on the first 50k training digits.
- Run A: Adam lr 2e-4, β1 0.5 (Adam is from 2015, after the paper), 60 epochs, 188 s. Parzen window on 10,000 samples, σ chosen from {0.08 … 0.3} on 2,000 held-out digits (best 0.20), scored on the 10,000 test digits: **142.7 ± 1.9** vs the paper's 225 ± 2.
- Real training digits scored the same way (σ 0.18): **244.4 ± 1.8**.
- Run B: momentum SGD in the paper's style: losses became NaN by epoch 10; no score. Shown on screen as diverged.
- Samples by epoch (fixed z): after epoch 5 nearly all samples are "1"-like strokes (an early collapse), recovering to varied digits by epoch 60. Nearest neighbours by pixel distance over the 50k training digits (mean L2 distances 1.5–5.6). Interpolation: 10 straight lines in z, 11 steps each.

**E4 — "Helvetica" test.** 8 Gaussians (σ 0.05) on a circle of radius 2; G MLP 16-128-128-2, D 2-128-128-1, Adam 1e-3, 8,000 D steps, 3 seeds. A cluster counts if ≥ 1% of 10,000 samples lie within 3σ of its centre.
- 1 G step per D step: 6, 8, 8 clusters (mean 7.3); share of samples near a cluster 0.93, 0.75, 0.95.
- 5 G steps per D step: 8, 8, 8 clusters; 0.94, 0.86, 0.89.
- On this toy problem overtraining G did **not** cause the collapse the paper warns about; the video says so.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
