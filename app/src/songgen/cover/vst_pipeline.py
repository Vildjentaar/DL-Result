"""Prepare a VST render job and mix its instrumental WAV with the aligned lead."""

import argparse
import json
from math import gcd, isfinite
import os
from pathlib import Path
import subprocess
import sys

from mido import MidiFile, MidiTrack
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

NOTE_EVENTS = {"note_on", "note_off", "polytouch"}
ROLES = {"rhythm", "bass", "drums", "harmony_color", "guitar_feature"}


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def remap_track(track, drum_map, semitones):
    """Keep event timing while changing pitches and removing GM program changes."""
    mapped = MidiTrack()
    pending = 0
    for msg in track:
        pending += msg.time
        if msg.type == "program_change":
            continue
        if msg.type in NOTE_EVENTS:
            if drum_map is not None and msg.note not in drum_map:
                raise ValueError(f"Drum profile is missing source MIDI note {msg.note}")
            note = drum_map[msg.note] if drum_map is not None else msg.note + semitones
            if not 0 <= note <= 127:
                raise ValueError(f"Mapped MIDI note {note} is outside 0–127 on {track.name!r}")
            msg = msg.copy(note=note)
        mapped.append(msg.copy(time=pending))
        pending = 0
    return mapped


def build_job(handoff, out, profile):
    """Build DAW input files on the handoff's shared timeline."""
    source = read_json(handoff / "render_manifest.json")
    source_wav = source.get("aligned_vocal_or_lead")
    if not source_wav or not (handoff / source_wav).is_file():
        raise ValueError("No aligned vocal/lead WAV. Supply a lead stem or enable vocal separation.")
    if not isinstance(profile.get("drum_map"), dict) or not profile["drum_map"]:
        raise ValueError("Provide the target kit's drum_map; explicitly list identity mappings if appropriate")
    drum_map = {int(k): v for k, v in profile["drum_map"].items()}
    if any(not 0 <= k <= 127 or type(v) is not int or not 0 <= v <= 127 for k, v in drum_map.items()):
        raise ValueError("drum_map expects source and destination MIDI note numbers in 0–127")
    transpose = profile.get("transpose_semitones", {})
    if any(role not in ROLES - {"drums"} or type(shift) is not int for role, shift in transpose.items()):
        raise ValueError("transpose_semitones expects a non-drum instrument role and integer semitone shift")
    role_paths = {role: handoff / rel for role, rel in source["roles"].items() if role in ROLES}
    if not role_paths:
        raise ValueError("No instrumental MIDI tracks found in the handoff")

    mapped_parts = {}
    instrumental = None
    for role, path in role_paths.items():
        part = MidiFile(path)
        if instrumental is None:
            instrumental = MidiFile(type=1, ticks_per_beat=part.ticks_per_beat, tracks=[part.tracks[0].copy()])
        if part.ticks_per_beat != instrumental.ticks_per_beat or part.tracks[0] != instrumental.tracks[0]:
            raise ValueError(f"{role} does not match the shared MIDI tempo map")
        for index, track in enumerate(part.tracks[1:], start=1):
            part.tracks[index] = remap_track(track, drum_map if role == "drums" else None, transpose.get(role, 0))
            instrumental.tracks.append(part.tracks[index].copy())
        mapped_parts[role] = part

    out.mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir()
    instrumental.save(out / "instrumental.mid")
    for role, part in mapped_parts.items():
        part.save(out / "parts" / f"{role}.mid")

    job = {
        "schema_version": 1,
        "instrumental_midi": "instrumental.mid",
        "roles": {role: f"parts/{role}.mid" for role in mapped_parts},
        "aligned_lead_wav": os.path.relpath(handoff / source_wav, out),
        "instrumental_wav": "instrumental.wav",
        "time_origin": "Start at MIDI tick zero and preserve leading silence",
        "midi_duration_seconds": instrumental.length,
        "profile": profile,
    }
    path = out / "render_job.json"
    write_json(path, job)
    return path


def mix_job(job_path, instrumental_path, output_path, backing_db=0.0, vocal_db=0.0):
    job = read_json(job_path)
    backing_path = instrumental_path or job_path.parent / job["instrumental_wav"]
    lead_path = job_path.parent / job["aligned_lead_wav"]
    if backing_path.resolve() in {lead_path.resolve(), output_path.resolve()} or lead_path.resolve() == output_path.resolve():
        raise ValueError("Use distinct instrumental, lead and output WAV files")
    if output_path.suffix.lower() != ".wav" or output_path.exists():
        raise ValueError("Choose a new .wav output file")
    for path in (backing_path, lead_path):
        if not path.is_file():
            raise ValueError(f"WAV is missing: {path}")

    backing, rate = sf.read(backing_path, dtype="float64", always_2d=True)
    vocal, vocal_rate = sf.read(lead_path, dtype="float64", always_2d=True)
    if any(len(x) == 0 or x.shape[1] not in (1, 2) or not np.isfinite(x).all() for x in (backing, vocal)):
        raise ValueError("Render and lead must be nonempty, finite mono or stereo WAVs")
    if len(backing) / rate + 0.25 < job["midi_duration_seconds"]:
        raise ValueError("Render is shorter than the MIDI timeline. Export from tick zero through the MIDI end.")
    if vocal_rate != rate:
        factor = gcd(rate, vocal_rate)
        vocal = resample_poly(vocal, rate // factor, vocal_rate // factor, axis=0)
    if any(not isfinite(gain) or not -60 <= gain <= 24 for gain in (backing_db, vocal_db)):
        raise ValueError("Track gains must be finite and between -60 and +24 dB")

    frames = max(len(backing), len(vocal))
    channels = max(backing.shape[1], vocal.shape[1])
    mixed = np.zeros((frames, channels), dtype=np.float64)
    mixed[:len(backing)] += backing * 10 ** (backing_db / 20)
    mixed[:len(vocal)] += vocal * 10 ** (vocal_db / 20)
    peak = float(np.max(np.abs(mixed)))
    ceiling = 10 ** (-1 / 20)
    if peak > ceiling:
        mixed *= ceiling / peak
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, mixed, rate, subtype="PCM_24")
    return output_path


def prepare(args):
    if args.input.suffix.casefold() in {".mid", ".midi"}:
        raise ValueError("Use original audio for this command, or 'map' for an existing handoff")
    if not (args.separator_model or args.lead_stem):
        raise ValueError("Provide --separator-model or --lead-stem to retain an aligned vocal")
    command = [
        sys.executable, "-m", "songgen.cover.render_handoff", str(args.input), str(args.out / "handoff"),
        "--models", str(args.models), "--style", args.style, "--pitch-model", str(args.pitch_model),
    ]
    for name in ("separator_model", "lead_stem", "beat_model", "beat_guide", "cache_dir"):
        value = getattr(args, name)
        if value is not None:
            command.extend([f"--{name.replace('_', '-')}", str(value)])
    subprocess.run(command, check=True)
    return build_job(args.out / "handoff", args.out / "render", read_json(args.profile))


def render(job_path, command_path):
    command = read_json(command_path)
    if not isinstance(command, list) or not command or any(not isinstance(arg, str) for arg in command):
        raise ValueError("Renderer command must be a JSON array of command-line arguments")
    job = read_json(job_path)
    output = job_path.parent / job["instrumental_wav"]
    if output.exists():
        raise ValueError(f"Renderer output already exists: {output}")
    env = dict(os.environ, SONGGEN_RENDER_JOB=str(job_path.resolve()),
               SONGGEN_INSTRUMENTAL_WAV=str(output.resolve()))
    subprocess.run(command, env=env, check=True)
    if not output.is_file():
        raise ValueError(f"Renderer did not create the expected WAV: {output}")
    return output


def render_fl_project(job_path, executable, project):
    """Render a populated FL Studio project through its documented export CLI."""
    if not executable.is_file() or not project.is_file() or project.suffix.lower() != ".flp":
        raise ValueError("Select an FL Studio executable and an existing .flp project")
    job = read_json(job_path)
    output = (job_path.parent / job["instrumental_wav"]).resolve()
    if output.exists():
        raise ValueError(f"Renderer output already exists: {output}")
    command = [
        str(executable.resolve()), f"/R{output.stem}", "/Ewav",
        f"/O{output.parent}", str(project.resolve()),
    ]
    subprocess.run(command, check=True)
    if not output.is_file():
        raise ValueError(f"FL Studio did not create the expected WAV: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run"):
        sub = commands.add_parser(action)
        sub.add_argument("input", type=Path)
        sub.add_argument("out", type=Path)
        sub.add_argument("--profile", type=Path, required=True)
        sub.add_argument("--models", type=Path, default=Path("models"))
        sub.add_argument("--style", choices=("metal", "rock"), default="metal")
        sub.add_argument("--pitch-model", type=Path, required=True)
        for name in ("separator-model", "lead-stem", "beat-model", "beat-guide", "cache-dir"):
            sub.add_argument(f"--{name}", type=Path)
        if action == "run":
            sub.add_argument("--renderer-command", type=Path, required=True)
            sub.add_argument("--backing-db", type=float, default=0.0)
            sub.add_argument("--vocal-db", type=float, default=0.0)
    mapping = commands.add_parser("map", help="Prepare an existing render_handoff export")
    mapping.add_argument("handoff", type=Path)
    mapping.add_argument("out", type=Path)
    mapping.add_argument("--profile", type=Path, required=True)
    finish = commands.add_parser("finish", help="Mix a manually or automatically rendered WAV")
    finish.add_argument("job", type=Path)
    finish.add_argument("output", type=Path)
    finish.add_argument("--instrumental", type=Path)
    finish.add_argument("--fl-exe", type=Path)
    finish.add_argument("--fl-project", type=Path, help="Prepared FLP with plugins and MIDI already assigned")
    finish.add_argument("--backing-db", type=float, default=0.0)
    finish.add_argument("--vocal-db", type=float, default=0.0)
    args = parser.parse_args()

    try:
        if args.action == "map":
            result = build_job(args.handoff, args.out, read_json(args.profile))
        elif args.action == "finish":
            if bool(args.fl_exe) != bool(args.fl_project) or (args.fl_project and args.instrumental):
                raise ValueError("Pass --fl-exe and --fl-project together, or pass --instrumental")
            instrumental = args.instrumental
            if args.fl_project:
                instrumental = render_fl_project(args.job, args.fl_exe, args.fl_project)
            result = mix_job(args.job, instrumental, args.output, args.backing_db, args.vocal_db)
        else:
            result = prepare(args)
            if args.action == "run":
                instrumental = render(result, args.renderer_command)
                result = mix_job(result, instrumental, args.out / "cover.wav", args.backing_db, args.vocal_db)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(result)


if __name__ == "__main__":
    main()
