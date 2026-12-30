"""Portable standalone runner: Audio -> ONLY <stem>_metal_cover.mid + <stem>_vocals.wav."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mido
import soundfile as sf


def _detect_device_label() -> str:
    import torch
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio -> Metal Cover Full MIDI + Aligned Vocal WAV (2 outputs only)")
    parser.add_argument("input_audio", type=Path, help="Input audio file (.mp3, .wav, .flac, .m4a, .ogg)")
    parser.add_argument("--style", choices=("metal", "rock"), default="metal")
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--downbeat", type=float, default=None)
    parser.add_argument("--bars", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output dir (default: same folder as input audio)")
    args = parser.parse_args()

    input_path = args.input_audio.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Ses dosyasi bulunamadi: {input_path}")

    out_dir = args.out_dir.resolve() if args.out_dir is not None else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_root = Path(__file__).resolve().parent.parent
    models_dir = bundle_root / "models"
    planner = models_dir / "band_planner_v2b_s202.pt"
    vel_model = models_dir / "role_velocity_v4_modular_s42.pt"
    sep_model = models_dir / "955717e8-8726e21a.th"
    pitch_model = models_dir / "basic_pitch.onnx"
    beat_model = models_dir / "small0.ckpt"

    for p in (planner, vel_model, sep_model, pitch_model, beat_model):
        if not p.is_file():
            raise FileNotFoundError(f"Eksik model dosyasi: {p}")

    dev_desc = _detect_device_label()
    print(f"[Metal Cover Portable] Cihaz: {dev_desc}", flush=True)
    print(f"[Metal Cover Portable] Girdi: {input_path.name}", flush=True)

    from songgen.cover import cover_song

    stem = input_path.stem
    midi_out = out_dir / f"{stem}_metal_cover.mid"
    vocal_out = out_dir / f"{stem}_vocals.wav"

    with tempfile.TemporaryDirectory(prefix="metal_cover_work_") as tmp:
        work_dir = Path(tmp)
        argv = [
            "cover_song",
            str(input_path),
            str(planner),
            "-",
            str(work_dir),
            "--style", args.style,
            "--arrangement-mode", "E",
            "--full-song",
            "--add-solo",
            "--solo-mode", "melodic_v2",
            "--chord-mode", "bass_only",
            "--guitar-articulation", "tab_pick_v1",
            "--section-energy-mode", "role_guided_v3",
            "--harmony-color-mode", "color_layer_v1",
            "--velocity-model-checkpoint", str(vel_model),
            "--busy-lead-velocity-cap",
            "--export-aligned-lead",
            "--midi-only",
            "--cache-dir", str(work_dir / "cache"),
            "--separator-model", str(sep_model),
            "--pitch-model", str(pitch_model),
            "--beat-model", str(beat_model),
        ]
        if args.bpm is not None and args.bpm > 0:
            argv.extend(["--bpm", str(args.bpm)])
        if args.downbeat is not None and args.downbeat >= 0:
            argv.extend(["--downbeat", str(args.downbeat)])
        if args.bars is not None and args.bars > 0:
            argv.extend(["--bars", str(args.bars)])

        old_argv = sys.argv
        try:
            sys.argv = argv
            cover_song.main()
        finally:
            sys.argv = old_argv

        cov_mid = work_dir / "cover.mid"
        aligned_wav = work_dir / "aligned_lead.wav"
        if not cov_mid.is_file():
            raise RuntimeError("cover.mid uretilemedi.")
        shutil.copy2(cov_mid, midi_out)

        if aligned_wav.is_file():
            data, sr = sf.read(aligned_wav, dtype="float64", always_2d=True)
        else:
            # Fallback for instrumental / weak-vocal tracks where lead_mode chose 'other':
            # still align and export the Demucs vocals stem cleanly to exact MIDI beat grid!
            import json
            import numpy as np
            voc_cand = next((work_dir / "cache").glob("stems_*/vocals.wav"), None)
            if voc_cand is None or not voc_cand.is_file():
                raise RuntimeError("aligned_lead.wav veya Demucs vocals.wav uretilemedi.")
            cov_meta = json.loads((work_dir / "cover.json").read_text(encoding="utf-8"))
            beats = cov_meta.get("source_analysis", {}).get("beats_seconds", [])
            raw_v, sr = sf.read(voc_cand, dtype="float64", always_2d=True)
            if len(beats) >= 2:
                s0 = round(float(beats[0]) * sr)
                s1 = round(float(beats[-1]) * sr)
                frames = max(1, s1 - s0)
                left = max(0, s0)
                right = min(len(raw_v), max(left, s1))
                data = np.pad(raw_v[left:right], ((max(0, -s0), 0), (0, 0)))
                data = data[:frames]
                if len(data) < frames:
                    data = np.pad(data, ((0, frames - len(data)), (0, 0)))
            else:
                data = raw_v
            print("[Bilgi] Parca dusuk vokalli/enstrumantal algilandi; yine de hizali Demucs vokal stem'i kaydedildi.", flush=True)
        sf.write(vocal_out, data, sr, subtype="PCM_16")

    mid = mido.MidiFile(midi_out)
    tempos = [round(mido.tempo2bpm(m.tempo), 3) for m in mid.tracks[0] if m.type == "set_tempo"]
    bpm_str = f"{tempos[0]} BPM" if len(tempos) == 1 else f"{len(tempos)} tempo eventi"
    print("\n[TAMAMLANDI — Yalniz 2 dosya uretildi]", flush=True)
    print(f"  1) Metal Cover MIDI : {midi_out} ({bpm_str}, {mid.length:.3f} s)", flush=True)
    print(f"  2) Vokal Stem WAV   : {vocal_out} ({sr} Hz, {data.shape[1]} ch, {len(data)/sr:.3f} s, 16-bit PCM)", flush=True)


if __name__ == "__main__":
    main()
