"""Unified offline pipeline: Input Audio -> ONLY final rendered audio (.wav or .mp3)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _encode_mp3(src_wav: Path, dst_mp3: Path, bitrate: str = "320k") -> None:
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(src_wav),
        "-codec:a", "libmp3lame",
        "-b:a", bitrate,
        "-ar", "48000",
        "-ac", "2",
        str(dst_mp3),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"MP3 encoding failed: {result.stderr or result.stdout}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert an input audio file directly into a single final metal cover audio file (.wav or .mp3)."
    )
    parser.add_argument("input_audio", type=Path, help="Input audio file (.mp3, .wav, .flac, .m4a, .ogg)")
    parser.add_argument("output_audio", type=Path, help="Final output audio file (.wav or .mp3)")
    parser.add_argument("--style", choices=("metal", "rock"), default="metal")
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--downbeat", type=float, default=None)
    parser.add_argument("--bars", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode for stem/MIDI generation")
    parser.add_argument("--mp3-bitrate", default="320k", help="Bitrate when output is .mp3 (default: 320k)")
    parser.add_argument("--config", type=Path, default=None, help="Optional renderer config.json override")
    args = parser.parse_args()

    input_path = args.input_audio.resolve()
    if not input_path.is_file():
        print(f"ERROR: Input audio not found: {input_path}", file=sys.stderr)
        return 1

    output_path = args.output_audio.resolve()
    ext = output_path.suffix.lower()
    if ext not in (".wav", ".mp3"):
        print(f"ERROR: Output format must be .wav or .mp3 (got {output_path.suffix!r})", file=sys.stderr)
        return 1

    bundle_root = Path(__file__).resolve().parent.parent
    run_portable = bundle_root / "app" / "run_portable.py"
    renderer_py = bundle_root / "renderer" / "renderer.py"
    config_json = args.config.resolve() if args.config else (bundle_root / "renderer" / "config.json")

    for req in (run_portable, renderer_py, config_json):
        if not req.is_file():
            print(f"ERROR: Missing required pipeline file: {req}", file=sys.stderr)
            return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    with tempfile.TemporaryDirectory(prefix="metal_cover_pipeline_") as tmp:
        tmp_dir = Path(tmp)

        print(f"[1/3] Analyzing audio & generating MIDI + aligned vocals: {input_path.name}", flush=True)
        stage1 = [
            sys.executable, str(run_portable),
            str(input_path),
            "--style", args.style,
            "--out-dir", str(tmp_dir),
        ]
        if args.bpm is not None and args.bpm > 0:
            stage1.extend(["--bpm", str(args.bpm)])
        if args.downbeat is not None and args.downbeat >= 0:
            stage1.extend(["--downbeat", str(args.downbeat)])
        if args.bars is not None and args.bars > 0:
            stage1.extend(["--bars", str(args.bars)])
        if args.cpu:
            stage1.append("--cpu")

        r1 = subprocess.run(stage1)
        if r1.returncode != 0:
            print(f"ERROR: Stage 1 (audio -> MIDI/vocals) failed with exit code {r1.returncode}", file=sys.stderr)
            return r1.returncode

        midi_path = tmp_dir / f"{stem}_metal_cover.mid"
        vocal_path = tmp_dir / f"{stem}_vocals.wav"
        if not midi_path.is_file() or not vocal_path.is_file():
            print("ERROR: Stage 1 did not produce expected MIDI and vocal WAV files.", file=sys.stderr)
            return 1

        print("[2/3] Rendering instruments (AMH + CIRCVIT Bass + sfizz/Salamander) & mixing vocals...", flush=True)
        rendered_wav = tmp_dir / "final_mix.wav"
        stage2 = [
            sys.executable, str(renderer_py),
            "render",
            "--config", str(config_json),
            "--midi", str(midi_path),
            "--vocals", str(vocal_path),
            "--output", str(rendered_wav),
        ]
        r2 = subprocess.run(stage2)
        if r2.returncode != 0:
            print(f"ERROR: Stage 2 (audio render) failed with exit code {r2.returncode}", file=sys.stderr)
            return r2.returncode

        if not rendered_wav.is_file():
            print("ERROR: Stage 2 did not produce final_mix.wav.", file=sys.stderr)
            return 1

        print(f"[3/3] Writing final output (overwrite enabled): {output_path}", flush=True)
        tmp_out = tmp_dir / f"export{ext}"
        if ext == ".mp3":
            _encode_mp3(rendered_wav, tmp_out, bitrate=args.mp3_bitrate)
            shutil.copy2(tmp_out, output_path)
        else:
            shutil.copy2(rendered_wav, output_path)

    print(f"\n[DONE] Output saved to: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
