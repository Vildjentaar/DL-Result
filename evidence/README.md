# Reproducing the planner comparison (Table 1)

This folder contains the pre-extracted numeric feature dataset (`band_data.npz`), the reference results (`ablation.json`), and the scripts needed to verify and reproduce the paired baseline vs. BandPlanner V2b input-masking ablation reported in the paper.

## 1. Full model inference reproduction (CPU, no GPU or VST plugins needed)

From the repository root:

```powershell
python evidence/check_inputs.py --device cpu --out outputs/ablation_repeat.json
```

`check_inputs.py` automatically adds `app/src` to `sys.path` and defaults to:
- `--data evidence/band_data.npz`
- `--base models/band_planner_clean_v2.pt`
- `--v2b models/band_planner_v2b_s202.pt`

It loads both checkpoints in evaluation mode, verifies their SHA-256 digests against `ablation.json`, runs all five configurations (`clean_full`, `v2b_full`, `v2b_no_pitch`, `v2b_no_onsets`, `v2b_no_lead`) on the 779 internal test windows, and writes the full JSON report. Minor last-decimal differences can arise across PyTorch versions near decision thresholds.

## 2. Retraining BandPlanner V2b from scratch

To retrain `BandPlannerV2b` across the three seeds (`42`, `101`, `202`) on the included numeric dataset:

```powershell
python scripts/train_band_planner_v2b.py --data evidence/band_data.npz --out outputs/band_planner_v2b
```

## 3. Quick arithmetic check (no PyTorch required)

```powershell
python evidence/recount.py
```

`recount.py` recomputes root accuracy and groove micro-F1 from aggregate counts in `ablation.json`. It verifies arithmetic only (not independent model inference).

## Protocol and boundaries

- **Source subset (`clean-band-v2-from-labeled-v3`):** Derived from GigaMIDI with leakage filtering (`scripts/prepare_clean_band_v2.py`). The kept manifest contains 1,603 train, 146 validation, and 184 internal-test MIDI files. `band_data.npz` stores 6,481 train windows (6,259 style-labeled), 613 validation windows, and 779 internal test windows as numeric feature tensors (no copyrighted MIDI/audio is redistributed).
- **Window representation:** Each input contains 16 half-bars (8 bars in 4/4). The first 12 features per half-bar encode normalized pitch-class duration; the last 8 are binary sixteenth-note onset flags. Style is held constant within each comparison.
- **Models & training:** The baseline is `models/band_planner_clean_v2.pt`. `BandPlannerV2b` (`models/band_planner_v2b_s202.pt`) has 596,981 trainable parameters, trained with AdamW (`lr=1.2e-3`, `wd=3e-2`, batch 64, 28 epochs), random 12-tone pitch transposition with equivariant labels, and validation selection across seeds 42, 101, and 202 (selected seed: 202). Loss combines chord CE, `0.35 ×` root CE, and `1.25 ×` masked style-weighted groove BCE.
- **Metrics:** Root accuracy evaluates the root of the argmax 36-class chord against MIDI-derived proxy labels (11,509 valid half-bars out of 12,464). Groove micro-F1 pools observed bass, rhythm guitar, kick, snare, and hi-hat positions; missing labels are masked. Fixed F1 uses `logit >= 0`; calibrated F1 uses per-role validation thresholds. Masked runs reuse the full V2b weights and thresholds.
- **Boundaries:** Zeroing pitch features while keeping onset flags is an inference-time reliance diagnostic (not retraining) and can lie outside the training distribution. The internal test split was reused across model iterations and does not measure perceptual listener preference.
- **Synthetic demo (`demo/`):** `demo/synth_40bar_input.mid` and `demo/synth_40bar_metal_v2b.mid` are the team's original 40-bar synthetic study and its BandPlanner V2b + Mode E export (151/151 lead notes preserved, 12-note guitar solo in bars 25–28). Open `demo/MIDI_Demo.html` in any browser to inspect them interactively.
