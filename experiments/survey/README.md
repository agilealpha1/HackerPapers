# Evidence: A Survey of Large Language Models — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/survey.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_exp.py` | Experiment / simulation script |
| `make_tests.py` | Experiment / simulation script |
| `results/dense4.json` | Raw JSON experiment output |
| `results/gpt2_chat.json` | Raw JSON experiment output |
| `results/moe30.json` | Raw JSON experiment output |
| `results/old_models.json` | Raw JSON experiment output |
| `results/picks.json` | Raw JSON experiment output |
| `results/small05.json` | Raw JSON experiment output |
| `results/tests.json` | Raw JSON experiment output |
| `results/values.json` | Raw JSON experiment output |

## Our own test (scripts/, sim/)
| Test | Word counter | Small network | GPT-2 124M | Qwen3-VL-4B | Qwen3-VL-30B |
|---|---|---|---|---|---|
| Next word, 500 places in our own scripts | 41 | 50 | 96 | 154 | 179 |
| Puzzles with four examples, 200 | 0 | 0 | 54 | 180 | 181 |

- The word counter and the small network were built by us from 17,005,207 words of Wikipedia (text8). The others were ready made. They differ in much more than size.
- The 4B model is nearly as good as the 30B model here. The film does not show it. So the gap to GPT-2 is not only about size; training and data matter too.
- Of the 25 last-letter puzzles, the 30B model solved 6. It solved all of the other seven kinds.

| 40 word problems | Digits only | Step by step |
|---|---|---|
| Qwen2.5-0.5B | 0 | 36 |
| Qwen3-VL-4B | 1 | 40 |
| Qwen3-VL-30B | 0 | 40 |

- In "digits only" the program lets the model write only digits. We first asked politely for only the number. The 30B model then started calculating in 33 of 40 replies and was cut off, so we did not use that result.
- The two settings differ in two ways: the freedom to write, and the line "Think step by step".
- Books: 40 invented titles and 40 famous novels. The 30B model named an author for all 40 invented titles, the 4B model for 38. Both got all 40 real authors. As far as we know, the invented titles do not exist.
- The book prompt was "Answer in one short sentence". We did not offer "I don't know", which may raise the number of made-up authors.
- The 30B model is a 2-bit file on a laptop. Each question was asked once, always taking the most likely word.
- GPT-2 and the three fruits: the most telling of eight requests we tried (sim/gpt2_chat.json).

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
