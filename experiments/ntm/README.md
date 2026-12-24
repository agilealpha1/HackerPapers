# Neural Turing Machines — evidence — Public Experiments

Reproducible code and raw JSON outputs for our independent experiments featured in the HackerPapers video.

- **Evidence & Fact-Check**: https://agilealpha1.github.io/HackerPapers/evidence/ntm.html
- **All HackerPapers Experiments**: https://github.com/agilealpha1/HackerPapers/tree/main/experiments

## Contents

| File | Description |
| :--- | :--- |
| `colab_ntm.py` | Experiment / simulation script |
| `ntm_data.py` | Experiment / simulation script |
| `results/ntm.json` | Raw JSON experiment output |

## Our own test (scripts/_colab_ntm.py → sim/ntm.json)
- Run: one Colab Tesla T4, PyTorch, batch 32, Adam lr 1e-3, gradient values clipped to ±10 (paper: RMSProp; we changed the optimiser). Started 24 Dec 2026.
- Task: as in Sec. 4.1. Random 8-bit vectors, length 1–20 (uniform), then a delimiter step, then no input while the network answers. Loss: cross-entropy on the answer, in bits per list.
- NTM (our implementation of Secs. 3.1–3.3): LSTM controller with 100 units, memory 128 × 20 initialised to the constant 1e-6 (after Collier and Beel 2018), one read head and one write head, shifts −1/0/+1, sharpening γ = 1 + softplus. 62,880 parameters. (Paper's NTM-LSTM for copy: 67,561.)
- LSTM baseline: 3 stacked layers of 256 units, as in the paper's Table 3. 1,328,136 parameters (paper: 1,352,969; small differences in bias and output layers).
- Stopping rule: train until the last five logged averages (each over 200 batches) were all below 0.02 bits per list, or until a time budget (NTM 55 min, LSTM 35 min). Both stopped by the error rule: NTM after 396,800 lists (32.3 min), LSTM after 3,219,200 lists (9.5 min). Fewer lists, but more wall time for the NTM: its steps are slower.
- Only one NTM seed was needed (the script would have tried a second seed if the first failed at length 20).
- Test: 200 new random lists per length, outputs rounded at 0.5, wrong bits counted per list.

| length | NTM wrong bits (perfect lists) | LSTM wrong bits (perfect lists) |
|---|---|---|
| 10 | 0 (100%) | 0 (100%) |
| 20 | 0 (100%) | 0.04 (96%) |
| 30 | 0 (100%) | 40.0 (0%) |
| 50 | 0 (100%) | 131.2 (0%) |
| 80 | 0 (100%) | 257.9 (0%) |
| 100 | 30.5 (87%) | 342.2 (0%) |
| 120 | 83.9 (72.5%) | 425.2 (0%) |

- Memory trace (one length-20 list): write weights peak at slot t for input step t (weights 0.99–1.0); at the delimiter the read head jumps to slot 0 and then reads slots 0, 1, …, 19 with weights ≥ 0.98; the output matches the input exactly. Before the delimiter the read head drifts weakly (weights 0.2–0.6) over slots 118–127; not shown in the 3D view (window: slots 0–43).
- Caveat: one seed, one GPU, one short task; small reimplementation, not the authors' code. The failures at 100 and 120 are not explained here.

## Restrictions & Caveats

- These scripts and JSON files are our own independent small-scale tests (labeled *"our own test, not from the paper"* in the video), not official benchmark reproductions.
- All local paths, personal identifiers, and private staging repository names have been stripped for public release.
