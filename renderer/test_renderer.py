import tempfile
import json
import unittest
from pathlib import Path

import dawdreamer as daw
import mido
import numpy as np
import soundfile as sf

from renderer import prepare, stereo, finish_mix, render_exact, check_worker_result


class RendererTests(unittest.TestCase):
    def test_shutdown_crash_requires_completed_valid_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"drums.wav"
            audio = np.zeros((100,2)); audio[10] = .5
            sf.write(output, audio, 48000, subtype="FLOAT")
            marker = Path(str(output)+".json")
            marker.write_text(json.dumps({"status":"completed", "track":"drums"}))
            _, meta = check_worker_result(3221225477, output, "drums", 100, 48000, True)
            self.assertTrue(meta["shutdown_crash_accepted"])
            with self.assertRaises(RuntimeError):
                check_worker_result(3221225477, output, "drums", 100, 48000, False)
            with self.assertRaises(RuntimeError):
                check_worker_result(1, output, "drums", 100, 48000, True)
            marker.write_text(json.dumps({"status":"incomplete", "track":"drums"}))
            with self.assertRaises(RuntimeError):
                check_worker_result(3221225477, output, "drums", 100, 48000, True)

    def test_fractional_frame_duration(self):
        engine = daw.RenderEngine(48000, 512)
        pulse = np.zeros((2, 5000), dtype=np.float32)
        pulse[:, 123] = .25
        processor = engine.make_playback_processor("pulse", pulse)
        engine.load_graph([(processor, [])])
        audio = render_exact(engine, .1000125, 48000, 512)
        self.assertEqual(audio.shape, (4801, 2))
        self.assertEqual(int(np.argmax(audio[:, 0])), 123)

    def source(self, folder):
        midi = mido.MidiFile(ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.MetaMessage("set_tempo", tempo=1000000, time=480),
            mido.MetaMessage("end_of_track", time=480)]))
        midi.tracks.append(mido.MidiTrack([
            mido.MetaMessage("track_name", name="test"),
            mido.Message("program_change", program=30),
            mido.Message("note_on", note=60, velocity=90, time=240),
            mido.Message("pitchwheel", pitch=512, time=240),
            mido.Message("note_off", note=60, time=480)]))
        path = Path(folder)/"source.mid"
        midi.save(path)
        return path

    def test_mapping_tempo_bend_and_program_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"tracks": {"test": {"channel": 2, "note_map": {"60": 62}}}}
            jobs, seconds = prepare(self.source(tmp), cfg, tmp)
            self.assertAlmostEqual(seconds, 1.5)
            result = mido.MidiFile(jobs[0]["midi"])
            self.assertAlmostEqual(result.length, seconds)
            self.assertEqual(jobs[0]["bends"], 1)
            self.assertEqual(jobs[0]["removed_programs"], 1)
            notes = [m for m in result.tracks[0] if m.type in ("note_on", "note_off")]
            self.assertEqual([(m.note,m.channel) for m in notes], [(62,1),(62,1)])
            bend = next(m for m in result.tracks[0] if m.type == "pitchwheel")
            self.assertEqual(bend.pitch, 512)

    def test_unknown_track_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Unknown"):
                prepare(self.source(tmp), {"tracks": {}}, tmp)

    def test_unmapped_drum_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"tracks": {"test": {"strict_note_map": True, "note_map": {}}}}
            with self.assertRaisesRegex(ValueError, "Unmapped"):
                prepare(self.source(tmp), cfg, tmp)

    def test_mix_preserves_sample_zero_and_peak_ceiling(self):
        vocal = np.zeros((480,1), dtype=np.float32)
        vocal[123] = 2
        mix, metrics = finish_mix(stereo(vocal), -1)
        self.assertEqual(int(np.argmax(mix[:,0])), 123)
        self.assertAlmostEqual(metrics["output_sample_peak"], 10**(-1/20))
        with self.assertRaises(ValueError):
            finish_mix(np.zeros((10,2)), -1)

    def test_real_dawdreamer_playback_without_ui(self):
        engine = daw.RenderEngine(48000,512)
        pulse = np.zeros((2,4800), dtype=np.float32)
        pulse[:,123] = .25
        processor = engine.make_playback_processor("pulse", pulse)
        engine.load_graph([(processor,[])])
        engine.render(.1)
        audio = engine.get_audio()
        self.assertEqual(audio.shape, (2,4800))
        self.assertEqual(int(np.argmax(audio[0])), 123)
        self.assertAlmostEqual(float(audio.max()), .25)


if __name__ == "__main__":
    unittest.main()
