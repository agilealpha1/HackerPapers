# Evidence: A Neural Conversational Model (arXiv 1506.05869) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/ncm.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `ncm_exp.py` | Experiment / simulation script |
| `results/log_summary.json` | Raw JSON experiment output |
| `results/result.json` | Raw JSON experiment output |

## Our own test (scripts/ncm_exp.py, sim/result.json, sim/colab_ncm.log)
- Cornell Movie-Dialogs, both sides at most 20 tokens, 142,423 training pairs, 7,261 held-out pairs (5% of movies). 20K vocabulary, 99.2% coverage. `<unk>` and end-of-reply are counted.
- Kneser-Ney 3-gram 48.85; reply-only LSTM 39.75; seq2seq LSTM 38.05. One run each, seed 0, Colab T4.
- Checkpoints were chosen on the same held-out movies that are reported, so both LSTM scores are slightly optimistic. The 1.7-point gap between them comes from one seed.
- 1,000 held-out lines, greedy: 10 most common replies 87.6% of output (real replies 4.6%); 557 contain "don't know" (real 18); mean length 4.4 vs 8.3 tokens, punctuation counted.
- 32 questions about itself: 19 answered exactly "i don't know ."; "are you married ?" and "are you single ?" both "no .".
- ch7 scatter: encoder state of 1,500 lines, PCA to 3-D, 25% of the variance.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
