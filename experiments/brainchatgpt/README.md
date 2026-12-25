# Evidence — Your Brain on ChatGPT (arXiv 2506.08872) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/brainchatgpt.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_essays.py` | Experiment / simulation script |
| `results/A0.json` | Raw JSON experiment output |
| `results/A1.json` | Raw JSON experiment output |
| `results/B_ART.json` | Raw JSON experiment output |
| `results/B_HAPPINESS.json` | Raw JSON experiment output |
| `results/B_LOYALTY.json` | Raw JSON experiment output |
| `results/summary.json` | Raw JSON experiment output |

## Simulations and illustrations
- ch3 S02: simulated coupled signals, B_t = 0.55 B_{t-1} + 0.9 A_{t-3} + noise (seed 11); least-squares prediction error drop computed live. Illustrates the idea behind directed transfer function, not the paper's data.
- ch3 S03: links on the two heads are schematic (labelled on screen).
- ch4: tube radius proportional to the paper's dDTF values; electrode positions from the standard 10–20 layout.
- ch1 hero: one sheet per student; counts are the paper's, which sheets darken within a group is arbitrary (seed 7).

## Our own test (not from the paper)
Script: scripts/_colab_essays.py (Colab L4, 2026-12-25). Results: sim/A0.json, A1.json, B_LOYALTY.json, B_HAPPINESS.json, B_ART.json.
- Data: PERSUADE 2.0 via nlpatunt/D_persuade_2 train.csv; independent task, grade 10 or higher (grades in the A0 sample: 11 ×46, 12 ×9, 10 ×5). Only two prompts had at least 60 such essays: Distance learning, Summer projects. 60 essays sampled per prompt (random_state 7).
- Model: Qwen/Qwen2.5-3B-Instruct fp16, temperature 0.7, top_p 0.8, 650 new tokens, 60 essays per prompt from the corpus assignment text + "Write an essay of about 350 words".
- Similarity: all-MiniLM-L6-v2 on the first 300 words, mean over all pairs.

| Prompt | Students cos | Model cos | Students distinct-3 | Model distinct-3 |
|---|---|---|---|---|
| Distance learning | 0.635 | 0.836 | 0.857 | 0.626 |
| Summer projects | 0.700 | 0.854 | 0.824 | 0.593 |
| Mean (on screen) | 0.67 | 0.84 | 84% | 61% |

- SAT prompts (model only, 40 essays each): LOYALTY cos 0.826, HAPPINESS 0.816, ART 0.841. ART: 8/40 essays contain "To Kill a Mockingbird" (counted in full texts; the capitalised-word proxy in the script is noisy, e.g. "Critically"). HAPPINESS: Aristotle 9/40, Seligman 9/40.
- Caveats: one small model, two student prompts, one embedding model; essays by students are longer (579 vs 464 words mean in A0), so only the first 300 words are compared.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
