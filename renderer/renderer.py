"""Offline MIDI/vocal renderer. Only the explicit setup command opens an editor."""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for inst in cfg["instruments"].values():
        for key in ("plugin", "state", "sfz", "renderer"):
            if key in inst:
                p = Path(inst[key])
                inst[key] = str(p if p.is_absolute() else path.parent / p)
    return cfg


def prepare(source, cfg, folder):
    midi = mido.MidiFile(source)
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Only synchronous PPQ MIDI files are supported")
    conductor = []
    end_tick = 0
    for track in midi.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type in ("set_tempo", "time_signature", "key_signature"):
                conductor.append((tick, msg.copy(time=0)))
        end_tick = max(end_tick, tick)
    jobs = []
    seen = set()
    for track in midi.tracks:
        if not any(m.type == "note_on" and m.velocity for m in track):
            continue
        name = track.name
        if name not in cfg["tracks"] or name in seen:
            raise ValueError(f"Unknown or duplicate musical track: {name!r}")
        seen.add(name)
        route = cfg["tracks"][name]
        events = list(conductor)
        tick = notes = bends = removed_programs = 0
        used = set()
        for msg in track:
            tick += msg.time
            if msg.is_meta:
                continue
            if msg.type == "program_change":
                removed_programs += 1
                continue
            if msg.type == "sysex":
                raise ValueError("SysEx requires an explicit handling policy")
            msg = msg.copy(time=0)
            if hasattr(msg, "channel"):
                msg.channel = route.get("channel", 1) - 1
            if msg.type in ("note_on", "note_off", "polytouch"):
                mapping = route.get("note_map", {})
                if route.get("strict_note_map") and str(msg.note) not in mapping:
                    raise ValueError(f"Unmapped note {msg.note} in {name}")
                msg.note = int(mapping.get(str(msg.note), msg.note)) + route.get("transpose", 0)
                low, high = route.get("range", [0, 127])
                if not low <= msg.note <= high or not 0 <= msg.note <= 127:
                    raise ValueError(f"Out-of-range note {msg.note} in {name}")
                if msg.type == "note_on" and msg.velocity:
                    notes += 1
                    used.add(msg.note)
            bends += msg.type == "pitchwheel"
            events.append((tick, msg))
        # Explicit optional articulation switches, supplied as integer MIDI notes.
        for switch in route.get("keyswitches", []):
            start = int(switch.get("tick", 0))
            channel = route.get("channel", 1) - 1
            events.insert(0, (start, mido.Message("note_on", channel=channel,
                note=switch["note"], velocity=switch.get("velocity", 100))))
            events.append((start + switch.get("duration_ticks", 30),
                mido.Message("note_off", channel=channel, note=switch["note"])))
        events.sort(key=lambda event: event[0])
        mapped = mido.MidiFile(type=0, ticks_per_beat=midi.ticks_per_beat)
        dest = mido.MidiTrack()
        mapped.tracks.append(dest)
        previous = 0
        for tick, msg in events:
            dest.append(msg.copy(time=tick - previous))
            previous = tick
        dest.append(mido.MetaMessage("end_of_track", time=max(0, end_tick - previous)))
        path = Path(folder) / f"part-{len(jobs)}.mid"
        mapped.save(path)
        jobs.append(dict(track=name, midi=str(path), notes=notes, bends=bends,
                         removed_programs=removed_programs, pitches=sorted(used)))
    if not jobs:
        raise ValueError("No musical tracks found")
    return jobs, midi.length


def stereo(audio):
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("Expected mono or stereo audio")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinity")
    return np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio


def finish_mix(audio, ceiling_db):
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8 or not np.isfinite(audio).all():
        raise ValueError("Silent or invalid final mix")
    gain = min(1.0, 10 ** (ceiling_db / 20) / peak)
    return audio * gain, dict(pre_gain_peak=peak, master_gain_db=20 * math.log10(gain),
                              output_sample_peak=peak * gain)


def render_exact(engine, duration, sample_rate, block_size, advance=0, output_channels=None):
    frames = round(duration * sample_rate)
    # DawDreamer truncates fractional frame durations. Render a spare block,
    # then trim to the requested frame count without moving timeline zero.
    engine.render((frames + advance + block_size) / sample_rate)
    audio = engine.get_audio().T
    if output_channels is not None:
        audio = audio[:, output_channels]
    audio = stereo(audio)
    audio = audio[advance:advance + frames]
    if len(audio) != frames:
        raise RuntimeError(f"Expected {frames} frames, received {len(audio)}")
    return audio


def worker_sfizz(args, cfg, route, inst):
    sr = cfg["sample_rate"]
    expected_frames = round(args.duration * sr)
    advance = int(route.get("latency_correction_samples", 0))
    if advance < 0:
        raise ValueError("latency_correction_samples must be nonnegative")
    renderer = inst.get("renderer", "sfizz_render")
    with tempfile.TemporaryDirectory(prefix="sfizz-render-") as tmp:
        raw_wav = Path(tmp) / "raw.wav"
        command = [
            renderer,
            "--sfz", inst["sfz"],
            "--midi", args.midi,
            "--wav", str(raw_wav),
            "-s", str(sr),
            "-b", str(cfg["block_size"]),
        ]
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=cfg["worker_timeout_seconds"])
        if result.returncode:
            raise RuntimeError(f"sfizz_render failed ({result.returncode}): {result.stderr or result.stdout}")
        audio, rate = sf.read(raw_wav, always_2d=True, dtype="float32")
    if rate != sr:
        divisor = math.gcd(sr, rate)
        audio = resample_poly(audio, sr // divisor, rate // divisor, axis=0)
    audio = stereo(audio)
    audio = audio[advance:advance + expected_frames]
    if len(audio) < expected_frames:
        pad = np.zeros((expected_frames - len(audio), 2), dtype=audio.dtype)
        audio = np.vstack([audio, pad])
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        raise RuntimeError(f"Silent instrument: {args.track}; check SFZ file and MIDI notes")
    sf.write(args.output, audio, sr, subtype="FLOAT")
    Path(args.output + ".json").write_text(json.dumps(dict(status="completed", track=args.track,
        frames=len(audio), sample_rate=sr, channels=audio.shape[1], peak=peak,
        reported_latency_samples=0, applied_correction_samples=advance, backend="sfizz")))


def worker(args):
    cfg = load_config(args.config)
    route = cfg["tracks"][args.track]
    inst = cfg["instruments"][route["instrument"]]
    if inst.get("backend", "vst3") == "sfizz":
        worker_sfizz(args, cfg, route, inst)
        return
    import dawdreamer as daw
    sr = cfg["sample_rate"]
    engine = daw.RenderEngine(sr, cfg["block_size"])
    proc = engine.make_plugin_processor("instrument", inst["plugin"])
    if proc.load_state(inst["state"]) is False:
        raise RuntimeError("Plugin rejected saved state")
    time.sleep(inst.get("load_wait_seconds", 3))
    midi = mido.MidiFile(args.midi)
    # Supply host tempo as well as absolute-time MIDI, including tempo changes.
    merged = mido.merge_tracks(midi.tracks)
    ticks = sum(m.time for m in merged)
    bpm = np.full(ticks + 1, 120, dtype=np.float32)
    tick = 0
    for msg in merged:
        tick += msg.time
        if msg.type == "set_tempo":
            bpm[tick:] = mido.tempo2bpm(msg.tempo)
    engine.set_bpm(bpm, ppqn=midi.ticks_per_beat)
    if proc.load_midi(args.midi, clear_previous=True, beats=False, all_events=True) is False:
        raise RuntimeError("MIDI loading failed")
    engine.load_graph([(proc, [])])
    # Explicit calibrated correction; do not guess whether host already compensates.
    advance = int(route.get("latency_correction_samples", 0))
    if advance < 0:
        raise ValueError("latency_correction_samples must be nonnegative")
    audio = render_exact(engine, args.duration, sr, cfg["block_size"], advance,
                         inst.get("output_channels"))
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        raise RuntimeError(f"Silent instrument: {args.track}; check state, samples and MIDI channel")
    sf.write(args.output, audio, sr, subtype="FLOAT")
    Path(args.output + ".json").write_text(json.dumps(dict(status="completed", track=args.track,
        frames=len(audio), sample_rate=sr, channels=audio.shape[1], peak=peak,
        reported_latency_samples=proc.get_latency_samples(), applied_correction_samples=advance)))


def check_worker_result(returncode, output, track, expected_frames, sr, allow_shutdown_crash=False):
    """Accept the known shutdown error only after a fresh, complete artifact exists."""
    known_crash = returncode in (3221225477, -1073741819)
    if returncode and not (known_crash and allow_shutdown_crash):
        raise RuntimeError(f"{track} worker exited with code {returncode}")
    metadata = json.loads(Path(str(output) + ".json").read_text())
    if metadata.get("status") != "completed" or metadata.get("track") != track:
        raise RuntimeError(f"{track} has no matching completion marker")
    audio, rate = sf.read(output, always_2d=True)
    if rate != sr or audio.shape != (expected_frames, 2) or not np.isfinite(audio).all():
        raise RuntimeError(f"{track} produced invalid audio dimensions or samples")
    if np.max(np.abs(audio)) < 1e-8:
        raise RuntimeError(f"{track} produced silence")
    metadata["worker_exit_code"] = returncode
    metadata["shutdown_crash_accepted"] = bool(returncode)
    return audio, metadata


def setup(args):
    import dawdreamer as daw
    cfg = load_config(args.config)
    inst = cfg["instruments"][args.instrument]
    engine = daw.RenderEngine(cfg["sample_rate"], cfg["block_size"])
    proc = engine.make_plugin_processor("setup", inst["plugin"])
    if Path(inst["state"]).is_file():
        proc.load_state(inst["state"])
    print("Configure the instrument, wait for samples, then close its editor to save.", flush=True)
    proc.open_editor()
    Path(inst["state"]).parent.mkdir(parents=True, exist_ok=True)
    if proc.save_state(inst["state"]) is False:
        raise RuntimeError("State saving failed")
    print(inst["state"])


def instrument_status(inst):
    if inst.get("backend", "vst3") == "sfizz":
        return dict(backend="sfizz",
                    renderer_exists=Path(inst["renderer"]).is_file(),
                    sfz_exists=Path(inst["sfz"]).is_file())
    return dict(backend="vst3",
                plugin_exists=Path(inst["plugin"]).exists(),
                state_exists=Path(inst["state"]).is_file())


def render(args):
    cfg = load_config(args.config)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="metal-render-") as tmp:
        jobs, midi_duration = prepare(args.midi, cfg, tmp)
        if args.command == "inspect":
            report = dict(midi_duration_seconds=midi_duration, tracks=jobs,
                plugins={k: instrument_status(v) for k, v in cfg["instruments"].items()})
            for job in jobs:
                job.pop("midi")
            output.write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
            return
        if not args.vocals and not args.instrumental:
            raise ValueError("Provide --vocals or explicitly select --instrumental")
        if args.vocals and args.instrumental:
            raise ValueError("Choose either --vocals or --instrumental")
        for job in jobs:
            route = cfg["tracks"][job["track"]]
            if not route.get("mapping_confirmed", False):
                raise ValueError(f"Confirm mapping/preset for {job['track']} in config first")
            inst = cfg["instruments"][route["instrument"]]
            if inst.get("backend", "vst3") == "sfizz":
                if not Path(inst["renderer"]).is_file() or not Path(inst["sfz"]).is_file():
                    raise FileNotFoundError(f"Missing sfizz renderer or SFZ file for {route['instrument']}")
            elif not Path(inst["plugin"]).exists() or not Path(inst["state"]).is_file():
                raise FileNotFoundError(f"Missing plugin or saved state for {route['instrument']}")
        sr = cfg["sample_rate"]
        vocals = np.zeros((0, 2), dtype=np.float32)
        if args.vocals:
            vocals, source_sr = sf.read(args.vocals, always_2d=True, dtype="float32")
            vocals = stereo(vocals)
            if source_sr != sr:
                divisor = math.gcd(sr, source_sr)
                vocals = resample_poly(vocals, sr // divisor, source_sr // divisor, axis=0)
            if not len(vocals) or np.max(np.abs(vocals)) < 1e-8:
                raise ValueError("Vocal stem is empty or silent")
        duration = max(midi_duration, len(vocals) / sr) + cfg["tail_seconds"]
        mix = np.zeros((round(duration * sr), 2), dtype=np.float64)
        mix[:len(vocals)] += vocals * 10 ** (cfg["vocal_gain_db"] / 20)
        for index, job in enumerate(jobs):
            stem = str(Path(tmp) / f"stem-{index}.wav")
            command = [sys.executable, str(Path(__file__).resolve()), "worker",
                "--config", str(Path(args.config).resolve()), "--track", job["track"],
                "--midi", job["midi"], "--duration", str(duration), "--output", stem]
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=cfg["worker_timeout_seconds"])
            route = cfg["tracks"][job["track"]]
            inst = cfg["instruments"][route["instrument"]]
            try:
                audio, metadata = check_worker_result(result.returncode, stem,
                    job["track"], len(mix), sr, inst.get("allow_shutdown_crash", False))
            except Exception as error:
                raise RuntimeError(f"{error}; worker log: {result.stderr[-4000:]}") from error
            pan = float(route.get("pan", 0))
            if not -1 <= pan <= 1:
                raise ValueError("Pan must be between -1 and 1")
            # Stereo balance, retaining existing plugin stereo image at center.
            audio *= np.array([min(1, 1-pan), min(1, 1+pan)])
            mix += audio * 10 ** (route.get("gain_db", -12) / 20)
            job.update(metadata)
            job.pop("midi")
        mix, metrics = finish_mix(mix, cfg["sample_peak_ceiling_db"])
        sf.write(output, mix, sr, subtype="PCM_24")
        report = dict(status="completed", sample_rate=sr, channels=2,
            duration_seconds=len(mix)/sr, frames=len(mix), tracks=jobs, **metrics,
            limitations=["Sample-peak gain reduction, not LUFS mastering or true-peak limiting",
                         "Latency correction must be calibrated for the saved presets"])
        output.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "setup", "render", "worker"])
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--midi")
    parser.add_argument("--vocals")
    parser.add_argument("--instrumental", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--instrument")
    parser.add_argument("--track")
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    try:
        if args.command == "setup":
            if not args.instrument:
                parser.error("setup requires --instrument")
            setup(args)
        else:
            if not args.midi or not args.output:
                parser.error("--midi and --output are required")
            worker(args) if args.command == "worker" else render(args)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
