# Evidence — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/generalization.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_randlabels.py` | Experiment / simulation script |
| `results/gaussian.json` | Raw JSON experiment output |
| `results/p0.0.json` | Raw JSON experiment output |
| `results/p0.2.json` | Raw JSON experiment output |
| `results/p0.4.json` | Raw JSON experiment output |
| `results/p0.6.json` | Raw JSON experiment output |
| `results/p0.8.json` | Raw JSON experiment output |
| `results/p1.0.json` | Raw JSON experiment output |

## Our own test (not from the paper)
scripts/_colab_randlabels.py on a Tesla T4 (Colab). Small AlexNet as in App. A (1,387,786 parameters, matches Table 1), CIFAR-10 28×28 centre crop, per-image whitening, SGD momentum 0.9, lr 0.01 × 0.95 per pass, batch 128, fp16 autocast, no weight decay, no augmentation. Stop at 99.5% training accuracy. Labels corrupted with a seeded generator (1234). Results in sim/*.json (per-pass curves included).

| Run | Passes | Train | Test |
|---|---|---|---|
| true labels | 14 | 99.79% | 77.26% |
| 20% random | 21 | 99.68% | 63.63% |
| 40% random | 24 | 99.50% | 49.59% |
| 60% random | 28 | 99.73% | 35.99% |
| 80% random | 33 | 99.65% | 19.47% |
| 100% random | 41 | 99.79% | 9.58% |
| Gaussian noise images | 85 | 99.53% | 10.01% |

Caveats: one seed per run; the stop rule ends training at 99.5%, so "train" is a threshold, not a converged value. Our noise run fit slower than random labels (85 vs 41 passes); the paper (Inception, Fig. 1a) shows noise starting to converge sooner. The narration says so.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
