# Textbooks Are All You Need — evidence — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/textbooks.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_humaneval.py` | Experiment / simulation script |
| `results/codegen-2B-mono_clean.json` | Raw JSON experiment output |
| `results/codegen-2B-mono_typos.json` | Raw JSON experiment output |
| `results/phi-1_clean.json` | Raw JSON experiment output |
| `results/phi-1_typos.json` | Raw JSON experiment output |

## Our own test (scripts/_colab_humaneval.py → sim/*.json, he_data.py → openfilm/he_data.js)
- Run: one Colab Tesla T4, Hugging Face transformers, fp16, 24 Dec 2026. Models: microsoft/phi-1 (1,418,270,720 parameters as loaded) and Salesforce/codegen-2B-mono (2,779,356,160).
- Benchmark: openai/openai_humaneval, all 164 tasks. Greedy decoding, one try per task (pass@1), at most 384 new tokens, stop at a new top-level def/class/print/assert/comment. Each completion is run with the task's official test in a subprocess (10 s timeout), inside the Colab VM only.
- Typos: for each task, letters inside words of at least 4 letters in the docstring description are swapped with probability 0.3 (seeded per task); the function signature and the examples (from the first >>> or "example" line) are untouched.

| model | clean prompts | with typos | lost to typos | gained |
|---|---|---|---|---|
| phi-1 | 86 / 164 (52.4%) | 72 / 164 (43.9%) | 20 | 6 |
| CodeGen-2B-mono | 41 / 164 (25.0%) | 39 / 164 (23.8%) | 6 | 4 |

- Paper: phi-1 50.6% (83/164). Our 86/164 is close; small differences can come from the stop rules and the token limit. CodeGen-Mono 2.7B is not in Table 1; closest listed: CodeGen-Mono-350M 12.8%, 16.1B 29.3%.
- Example shown in ch7: HumanEval/18 (how_many_times), solved with the clean prompt, failed with typos ("Fnid how many tiems a given subtsring ...").
- Reading: phi-1 stays far ahead, but loses more tasks to typos (−14 net vs −2), in line with the paper's own Sec. 6 limitation. One run, one seed for the typos: a small test, not a benchmark.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
