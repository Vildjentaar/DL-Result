# Reproducing the planner comparison

Use repository revision c4ccc5e or check compatibility with the same versions of band_cover.py, band_train.py, band_plan.py and band_planner_v2.py. The experimental scripts in this folder are separate from the repository. No changes were pushed.

## Quick check with no model or data access

Run python recount.py in this directory. It computes root accuracy and micro-F1 from aggregate counts in ablation.json and checks the table. It verifies the arithmetic only. Do not present it as independent model inference.

## Repeat inference

Install the repository with its cover extras and PyTorch. From the repository root with this folder copied to evidence, run in PowerShell

    $env:PYTHONPATH = (Resolve-Path src).Path
    python evidence/check_inputs.py --device cpu --out repeat.json

Use --data, --base and --v2b to supply equivalent paths. Defaults are in check_inputs.py. Required inputs are the prepared clean_band_v2 band_data.npz and the two model weights. Compare SHA-256 values with ablation.json. No audio, plugins or GPU required for these metrics. A CPU repeat used torch 2.11.0+cu128, four threads, batches of 64 and both models in evaluation mode. Last decimal differences can result from arithmetic near decision thresholds. Use only trusted local model files.

For a public code release document access to the GigaMIDI version, preprocessing manifests, dependencies and checkpoints. Include the data preparation and training commands with portable paths. A public score table or demo alone does not reproduce model results. Do not publish restricted data, vendor assets, credentials or private machine paths.

## Protocol and boundaries

- Source subset clean-band-v2-from-labeled-v3. The kept manifest has 1,603 train, 146 validation and 184 internal-test MIDI files. The NPZ has 6,481 train windows, 613 validation windows and 779 internal test windows. V2b used 6,259 style-labeled train windows. File counts are not counts of independent compositions.
- Each input contains 16 half-bars. In each half-bar the first 12 features encode normalized pitch class duration. The last eight are binary onsets on a sixteenth-note grid. Style is held constant within each comparison.
- The baseline is the earlier trained clean planner. V2b has 596,981 parameters. The training script uses AdamW, 28 epochs, batch 64, learning rate 0.0012, random pitch transposition with matching labels, and validation selection over seeds 42, 101 and 202. Its training loss combines chord CE, 0.35 times root CE and 1.25 times masked, style-weighted groove BCE. The selected seed is 202. Do not present these single-checkpoint results as three-seed means.
- Root is the root of the argmax 36-class chord. The label comes from a MIDI-derived proxy, not a human annotation. Of 12,464 half-bars, 11,509 have proxy labels. Groove micro-F1 pools observed bass, guitar, kick, snare and hi-hat positions. Missing labels are masked. The fixed score uses logit >= 0. The calibrated score uses each checkpoint's per-role thresholds from validation. Each masked run reuses the full V2b thresholds.
- All ablation rows use the same selected V2b checkpoint, no retraining. Zeroing pitch features while keeping onset flags can be outside the training distribution. It tests reliance on a feature group, not the causal effect of a different architecture, learned motif recurrence, perceptual quality or the production renderer. The internal test split was used in earlier comparisons. This is a repeat analysis, not a fresh blind evaluation.
- Development records for six full songs showed identical lead and tempo for the planner comparison with Mode E. This is separate from planner test accuracy. The 40-bar demo is an original synthetic example from the team's handoff package. Its stacked lead notes and timing were verified directly on the exported MIDI. No human preference result is claimed.
