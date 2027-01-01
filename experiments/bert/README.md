# Evidence: BERT, Pre-training of Deep Bidirectional Transformers (arXiv 1810.04805) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/bert.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `bert_exp.py` | Experiment / simulation script |
| `results/few.json` | Raw JSON experiment output |
| `results/fill.json` | Raw JSON experiment output |
| `results/nsp.json` | Raw JSON experiment output |
| `results/sense.json` | Raw JSON experiment output |

## Our own tests (bert-base-uncased, one Colab T4)

| Test | Result |
|---|---|
| Hidden word, 4,000 AG News stories, one word each with at least 10 words on both sides, first guess among 13,864 words that are one piece in both models | BERT both sides 56.5%, GPT-2 small left side 36.4%, BERT left side only 9.3%, BERT right side only 16.6% |
| Difference BERT both sides minus GPT-2 | 20.0 points, 95% range 18.4 to 21.6 |
| BERT with the left side plus 1, 2, 3, 5, 8 words from the right | 36.8, 46.2, 49.8, 52.4, 54.3% |
| 20 words with several meanings (CoarseWSD-20), closest known example, average over words | input 57.4%, after layer 1 90.2%, after layer 12 96.4%; always the most common meaning 66.7% |
| Next sentence, 2,000 CNN news pairs of each kind, share of "yes" | true next 96.7%, same two swapped 94.1%, same story at least 6 sentences apart 85.2%, other story 23.4% |
| Movie reviews SST-2, 872 test sentences, average of 3 runs, 100 labels | BERT 83.1%, same network from nothing 56.4%, word counts 56.9% |
| Same, 10,000 labels | BERT 90.5%, from nothing 77.6%, word counts 79.2% |

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
