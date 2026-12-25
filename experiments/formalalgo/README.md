# Evidence — Formal Algorithms for Transformers (Phuong & Hutter 2022, arXiv 2207.09238) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/formalalgo.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_formal.py` | Experiment / simulation script |
| `colab_formal_src.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |
| `results/result_overlap_split.json` | Raw JSON experiment output |

## Our test
(filled in from sim/result.json)
Script: scripts/_colab_formal_src.py (run on Tesla T4). Data: the paper's own text, 42,953 characters, character level, vocabulary 139 (incl. mask/bos/eos). Split: blocks of 2048 chars, every 10th held out (2 of 20 blocks); no training chunk crosses a block edge.
Model: Algorithm 10 with l_max = 128, L = 4, H = 4, d_e = 128, d_mlp = 512. Parameters 845,312 = formula from Algorithm 10's parameter list (845,312).
Core pseudocode (Algorithms 1-7, 10) as Python: 27 non-blank lines. Attention vs torch scaled_dot_product_attention (causal, random inputs): max |diff| 3.0e-08. Causality: changing characters 41-64 changes predictions 1-40 by 0.0 (exactly 0), predictions 41-64 by 5.4e-03.
Random guessing: log2(136) = 7.09 bits per character.

| Run | updates | time | best held-out (bits/char) | final held-out | training text |
|---|---|---|---|---|---|
| alg13_0.0003 | 64,000 | 1731 s | 3.908 | 8.501 | 0.106 |
| alg13_0.001 | 64,000 | 1710 s | 3.967 | 9.447 | 0.084 |
| alg13_0.003 | 64,000 | 1709 s | 3.898 | 8.894 | 0.119 |
| adam_0.001 | 2,000 | 96 s | 3.813 | 7.294 | 0.103 |

All runs see 64,000 training sequences of 128 characters. Algorithm 13 runs: one sequence per update, plain SGD on the summed loss, as written. Adam: batches of 32, mean loss.
Caveat: two held-out blocks (4,096 characters) only; one seed per setting. An earlier run with overlapping chunks (sim/result_overlap_split.json) leaked training text into validation and is not used.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
