# Planning Rock and Metal Accompaniment from Multitrack MIDI

**Deep Learning Course Project 2026** — Demirhan Uray & Yusuf Kalkan (Akdeniz University)

End-to-end symbolic arrangement and offline rendering pipeline that converts an input MIDI or audio file (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`) into an editable multitrack metal/rock arrangement (`.mid`) and a rendered cover audio mix (`.wav` or `.mp3`).

```
Input Audio
  -> Stage 1 (app/run_portable.py): Demucs vocal/stem separation + beat tracking
     + pitch transcription + band planner -> temporary MIDI + aligned vocals
  -> Stage 2 (renderer/renderer.py): Offline instrument rendering
     (AMH guitar + CIRCVIT Bass + sfizz/Salamander drums) + vocal mix
  -> Stage 3 (app/run_pipeline.py): Write ONLY the final .wav or .mp3 output
     (overwrites existing output; deletes all intermediate files)
```

---

## Repository Contents

| Path | Description |
|---|---|
| `Run-MetalCover.ps1` | Single-command PowerShell entry point (`input -> output.wav\|mp3`) |
| `Cover-Audio.ps1` | Stage 1 only (`input -> <stem>_metal_cover.mid + <stem>_vocals.wav`) |
| `app/run_pipeline.py` | End-to-end orchestrator (temp folder cleanup, `.wav`/`.mp3` export) |
| `app/run_portable.py` | Audio -> MIDI + aligned vocal stem runner |
| `app/src/songgen/` | Band planner, arrangement, articulation, and audio analysis code |
| `models/` | Trained checkpoints (`band_planner_v2b_s202.pt`, `band_planner_clean_v2.pt`, `role_velocity_v4_modular_s42.pt`, `955717e8-8726e21a.th`, `small0.ckpt`, `basic_pitch.onnx`) |
| `renderer/renderer.py` | Headless DawDreamer (VST3) + `sfizz_render` (SFZ) renderer |
| `renderer/config.json` | Mix settings, drum map, and relative paths to plugins/SFZ/states |
| `renderer/states/` | Saved VST3 tone/routing state files (`ample*.state`, `bass.state`) |
| `renderer/tools/sfizz/` | `sfizz_render.exe` + `sfizz.dll` (Windows x64, v1.2.3) |
| `renderer/soundfonts/salamander-drumkit/` | Open-source Salamander Drumkit SFZ (`ALL.sfz` + compact samples) |
| `evidence/` | Pre-extracted numeric evaluation dataset (`band_data.npz`), reference metrics (`ablation.json`), and reproduction scripts (`check_inputs.py`, `recount.py`) |
| `scripts/` | Portable training and dataset preparation scripts (`train_band_planner_v2b.py`, `prepare_clean_band_v2.py`, `evaluate_band_chords.py`) |
| `demo/` | Original copyright-free 40-bar synthetic MIDI pair (`synth_40bar_input.mid`, `synth_40bar_metal_v2b.mid`) and interactive browser lab (`MIDI_Demo.html`) |

---

## External Assets (Google Drive)

GitHub rejects files larger than 100 MB, so the large plugin bundle (`metal_cover_plugins_bundle.zip`) is hosted separately:

- **Plugins & sfizz drum bundle (`metal_cover_plugins_bundle.zip`, ~833 MB):** `https://drive.google.com/drive/folders/1z68WdEPdaDVmW8jrht5iWX5WhC1dnpcR?usp=sharing`

Extract `metal_cover_plugins_bundle.zip` **directly into the root of `metal-cover-pipeline/`** (merging folders when prompted). It places every file in the exact path expected by `renderer/config.json`:

```
metal-cover-pipeline/
  renderer/
    plugins/
      AMH.vst3
      CIRCVIT Bass/
        Circvit Bass.vst3
        Circvit Bass_1_0_2_Samples.hr1
    tools/sfizz/bin/Release/
      sfizz_render.exe
      sfizz.dll
    soundfonts/salamander-drumkit/
      ALL.sfz
      Samples/
```

*(Note: `renderer/tools/sfizz/` and `renderer/soundfonts/salamander-drumkit/` are already included in this repo too, so merging simply keeps them in place.)*

> **Note on licensing:** Only place assets in a public Drive link that you have permission to redistribute. Do **not** upload personal activation/license files (such as `AMH_user.xml`). Users running AMH (Ample Metal Hellrazer) need their own valid installation/library under `%USERPROFILE%\Documents\Ample Sound\AMH\`.

Drums **do not** require Kontakt 7, Krimh Drums Free, or Native Access — they render directly through the bundled `sfizz_render.exe` and Salamander Drumkit SFZ.

---

## Setup (Windows 64-bit)

If you are **not** using the prebuilt portable `python/` folder, create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`Run-MetalCover.ps1` automatically selects Python in this order:
1. `python\python.exe` (embedded portable runtime, if present)
2. `.venv\Scripts\python.exe`
3. `python` on `PATH`

CUDA is detected automatically at startup; if unavailable, the script falls back to CPU.

---

## Usage

### Full pipeline (single output audio file)

```powershell
.\Run-MetalCover.ps1 "input.mp3" "output.wav"
.\Run-MetalCover.ps1 "input.mp3" "output.mp3"
```

If PowerShell blocks script execution:

```powershell
powershell -ExecutionPolicy Bypass -File .\Run-MetalCover.ps1 "input.mp3" "output.wav"
```

Optional flags: `-Style metal|rock`, `-Bpm <num>`, `-Downbeat <sec>`, `-Bars <int>`, `-Mp3Bitrate 320k`, `-Cpu`.

### Stage 1 only (no VST3 plugins required)

```powershell
.\Cover-Audio.ps1 "input.mp3"
```

Outputs `<stem>_metal_cover.mid` and `<stem>_vocals.wav` next to the input audio.

### Reproducing Paper Results (Table 1 & Training)

No GPU, audio files, or commercial VST3 plugins are required to reproduce the main planner comparison and input-masking ablation reported in the paper:

```powershell
# 1. Live PyTorch inference on CPU reproducing all 5 rows of Table 1 (779 internal test windows)
python evidence/check_inputs.py --device cpu --out outputs/ablation_repeat.json

# 2. Fast arithmetic verification from saved counts (no PyTorch required)
python evidence/recount.py

# 3. Retrain BandPlanner V2b across seeds 42, 101, 202 on the numeric dataset
python scripts/train_band_planner_v2b.py --data evidence/band_data.npz --out outputs/band_planner_v2b

# 4. Unit tests for MIDI mapping, mixing, and sfizz/DawDreamer rendering
cd renderer
..\.venv\Scripts\python.exe -m unittest -v test_renderer
```

See [evidence/README.md](evidence/README.md) for full protocol details, SHA-256 verification hashes, and evaluation boundaries.

### Interactive MIDI Demo (Offline)

Open `demo/MIDI_Demo.html` in any browser to inspect the original 40-bar synthetic MIDI (`demo/synth_40bar_input.mid`), the generated BandPlanner V2b + Mode E arrangement (`demo/synth_40bar_metal_v2b.mid`, preserving 151/151 lead notes with a 12-note guitar solo in bars 25–28), and the full experimental results.

---

## Known Limitations

- Audio rendering uses **64-bit Windows** desktop sessions (`sfizz_render.exe` is Windows x64; DawDreamer loads Windows VST3s).
- `renderer.py` applies sample-peak gain reduction to a `-1 dBFS` ceiling, not LUFS normalization or true-peak limiting.
- Plugin latency offsets (`latency_correction_samples`) default to `0` and have not been calibrated per preset.
- Salamander Drumkit samples peak lower than the AMH amp stems; adjust `tracks.drums.gain_db` in `renderer/config.json` to rebalance drums for a given track.
- Repeated runs of sample-based instruments may vary slightly due to internal round-robin sample selection.

---

## Third-Party Credits

- **sfizz** (BSD-2-Clause): https://github.com/sfztools/sfizz
- **Salamander Drumkit** by Alexander Holm (CC-BY-SA-3.0): https://sfzinstruments.github.io/salamander/
- **DawDreamer** by David Braun: https://github.com/DBraun/DawDreamer
- **Demucs**, **Basic Pitch**, and **beat_this** for source separation, pitch transcription, and beat tracking.
