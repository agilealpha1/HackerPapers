# Evidence — Sparsely-Gated Mixture-of-Experts (Shazeer et al. 2017, arXiv 1701.06538v1) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/sparsemoe.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_combined.py` | Experiment / simulation script |
| `colab_moe.py` | Experiment / simulation script |
| `colab_moe_src.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |

## Our own test (not from the paper)
Code: `scripts/_colab_moe_src.py` (run inside `scripts/_colab_combined.py`), Tesla T4 on Google Colab, raw output `sim/result.json`.

Setup: character-level language model, embedding → LSTM → sparsely gated MoE layer (noisy top-k gating, eqs. 1–11) → LSTM. Trained on this paper's own text (54,961 characters, 105 symbols), split into 2,048-character blocks with every 10th block held out (3 of 26). 800 steps, batch 32 × 128, lr 3e-3, 3 seeds per setting.

| Test | Result | Shown in |
|---|---|---|
| Eq. 9 smooth load P(x,i) vs 2,000,000 noise draws | largest gap 0.00075 (Monte Carlo noise ≈ 0.0004) | ch7 S01 |
| 32 experts, k = 4, no balancing loss | busiest ÷ average load 2.38× (mean of 3 seeds) | ch4 S01, ch7 S02 |
| w_importance 0.2, w_load 0 | 1.90× | ch7 S02 table line |
| w_importance 0, w_load 0.2 | 1.14× | ch7 S02 |
| both 0.1 | 1.14× | ch7 S02 |
| both 0.01 | 1.19× | ch7 S02 |
| both 1.0 | 1.11× | ch7 S02 |
| 4 / 32 / 256 experts, k = 4, both 0.1 | MoE params 0.26M / 2.1M / 16.9M (64×); best held-out bits/char 3.011 / 2.973 / 2.976; step 12 / 46 / 464 ms | ch7 S03 |

Caveats:
- The capacity gain (3.011 → 2.976, 0.035 bits) is smaller than the seed spread (the 4-expert seeds range 2.958–3.042). The narration's "more capacity helped even here" is stronger than the data supports; the on-screen line says the gap is within noise.
- Held-out loss rises after step ~300 in every run (final > best): 55k characters is far too little data, so we report best held-out values.
- Step time grows with expert count because our toy loops over experts; the paper's speed claims rely on batching across devices (Sec. 3) and are not tested here.
- Load ratio is measured on top-k counts per batch; the paper's Table 6 uses its own "max/mean load" on a 1-billion-word model. Same quantity in spirit, not comparable in scale.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
