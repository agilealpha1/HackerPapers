# TinyStories episode — evidence — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/tinystories.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_exp.py` | Experiment / simulation script |
| `results/exp.json` | Raw JSON experiment output |
| `results/paper_fig4.json` | Raw JSON experiment output |

## Our own tests (labelled "our own test" on screen)
Script: `scripts/_colab_exp.py`, run on one NVIDIA L4 (49.7 min). Raw output: `sim/exp.json`, log: `sim/colab_exp.log`.

**Two diets.** Two copies of one GPT-2-shaped model (width 256, 4 layers, 8 heads, context 256; 16.1M parameters, 3.2M outside the word table), same seed, 3600 steps × 64 × 256 = 59.0M tokens, one on TinyStories, one on WikiText-103 (raw). 15.2 and 15.1 minutes.
- Loss on held-out TinyStories: TinyStories model 1.62, Wikipedia model 6.66.
- Loss on held-out WikiText: TinyStories model 9.59, Wikipedia model 4.03.
- Story texts in chapter 5 are greedy continuations saved at steps 0, 50, 150, 300, 600, 1200, 2400, 3600. WikiText markup (@-@ etc.) was turned back into normal text for display.

**Fill-in test** (12 hand-written questions: 5 facts, 3 reasoning, 4 context; several follow prompts in the paper's Figs. 9–11). A question counts as right if the model gives more probability to the right word(s) than to the listed wrong ones (first token of each word).

| Model | Params (with word table) | Right | Mean P(right) | Loss on TinyStories | Repeated 4-grams in 3 greedy stories |
|---|---|---|---|---|---|
| TinyStories-1M | 3.7M | 3/12 | 0.23 | 2.05 | 0.06, 0.24, 0.02 |
| TinyStories-3M | 8.3M | 7/12 | 0.44 | 1.62 | 0.00, 0.03, 0.00 |
| TinyStories-8M | 19.7M | 8/12 | 0.50 | 1.36 | 0.00, 0.00, 0.00 |
| TinyStories-28M | 52.0M | 10/12 | 0.73 | 1.23 | 0.00, 0.00, 0.00 |
| TinyStories-33M | 68.5M | 12/12 | 0.78 | 1.22 | 0.00, 0.05, 0.00 |
| GPT-2 small | 124.4M | 10/12 | 0.45 | 2.45 | 0.92, 0.91, 0.76 |
| GPT-2 XL | 1557.6M | 11/12 | 0.66 | 1.94 | 0.13, 0.90, 0.65 |

Repetition = share of word 4-grams that already appeared earlier in the same continuation (greedy, 70–90 tokens). GPT-2 XL loops in 2 of 3 stories (0.90, 0.65).

**Copy check.** Our TinyStories model wrote 50 stories (temperature 0.8) from held-out beginnings. Of 4386 four-token pieces, 835 (19%) never appear in the 60M training tokens it saw. This uses tokens, not words, and only the text this model trained on, so it is not the same measurement as the paper's Fig. 16.

**Web companion** (`web/tinystories-anatomy*.html`): the top-8 next-token probabilities of our TinyStories model for its first 30 greedy steps (`trace` in `sim/exp.json`).

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
