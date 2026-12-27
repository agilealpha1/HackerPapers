# Evidence — Evaluating AGENTS.md (Gloaguen et al. 2026, arXiv 2602.11988) — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/agentsmd.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_combined.py` | Experiment / simulation script |
| `colab_ctx_src.py` | Experiment / simulation script |
| `results/result.json` | Raw JSON experiment output |

## Our own test (not from the paper)

One Colab job, Tesla T4, 5057 s for the experiment. Model Qwen/Qwen2.5-Coder-3B-Instruct (the job picks 7B only with at least 22 GB of GPU memory; the T4 got 3B). Scripts: scripts/minirepos.py (12 repos, 24 tasks, validated by scripts/validate_repos.py: every hidden test fails on the base repo and passes with the reference fix) and scripts/_colab_ctx_src.py. Raw output: sim/result.json.

Setup. Each repo is a few small Python files plus a README. For each repo the model first writes its own AGENTS.md from an /init-style prompt (greedy, one file per repo; median 254 words); the hand-written file is 19–34 words and states the repo's one house rule. Every task is then answered in one shot with the full repo in the prompt, no tools, no test runs: 24 tasks × 3 settings × 5 samples (temperature 0.7, top-p 0.9) = 360 answers, graded by hidden tests in a fresh directory (20 s timeout). Half the tasks are ordinary bug fixes; half only pass if the fix uses the house rule (e.g. money.round_half_up).

| Tasks | no file | model's own file | hand-written |
|---|---|---|---|
| all 24 | 21.7% ± 4.5 | 37.5% ± 6.8 | 48.3% ± 6.1 |
| ordinary (12) | 25.0% ± 7.0 | 43.3% ± 11.0 | 53.3% ± 8.3 |
| house rule (12) | 18.3% ± 5.8 | 31.7% ± 8.3 | 43.3% ± 9.2 |

Success = mean over tasks of the per-task pass rate; ± one standard error over tasks.

| Paired bootstrap over tasks (10,000 resamples) | difference | 95% CI | p |
|---|---|---|---|
| all: own file − none | +15.8 | -1.7 to 32.5 | 0.086 |
| all: hand-written − none | +26.7 | 11.7 to 40.8 | 0.001 |
| all: hand-written − own file | +10.8 | -2.5 to 24.2 | 0.12 |
| plain: own file − none | +18.3 | -3.3 to 40.0 | 0.108 |
| plain: hand-written − none | +28.3 | 3.3 to 51.7 | 0.031 |
| plain: hand-written − own file | +10.0 | -20.0 to 36.7 | 0.492 |
| convention: own file − none | +13.3 | -3.3 to 31.7 | 0.159 |
| convention: hand-written − none | +25.0 | 5.0 to 45.0 | 0.019 |
| convention: hand-written − own file | +11.7 | -16.7 to 40.0 | 0.412 |

Prompt length (input + output tokens per answer): 503.0 with no file, 912.8 with the model's own file (+81.5%), 580.7 hand-written (+15.4%).
Answers with no usable patch (no `# file:` block that changed a file): 41% no file, 38% own file, 28% hand-written.
Answers that call the repo's helper on house-rule tasks: 43.3% / 58.3% / 71.7%.

Reading. Unlike the paper, both files helped this model, on ordinary fixes as much as on house-rule tasks, and only the hand-written file's gain is significant. The setup differs from the paper's in ways that favour context files: a 3B model, one look at the code, no tools to explore or run tests, and many no-file answers that never produced a usable patch. The narration says so and offers the missing tools as a possible reason, not a proven one.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
