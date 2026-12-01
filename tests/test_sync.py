import csv
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from sync import (PATTERN_DURATION_S, align, find_sync, fit_clock,  # noqa: E402
                  make_sync_signal, match_events)


def scene(sr, seconds, beep_times, seed=0, gain=0.3, noise=0.01, clicks=()):
    """Mic-like audio: hiss, hum, sync beeps and optional 3 kHz vocal clicks."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    x = noise * rng.standard_normal(t.size) + 0.02 * np.sin(2 * np.pi * 60 * t)
    sig = make_sync_signal(sr, amplitude=gain)
    for b in beep_times:
        i = int(round(b * sr))
        x[i:i + sig.size] += sig
    for c in clicks:
        i, n = int(c * sr), int(0.03 * sr)
        x[i:i + n] += 0.3 * np.hanning(n) * np.sin(2 * np.pi * 3000 * np.arange(n) / sr)
    return x


def write_wav(path, x, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def test_finds_beeps_to_sub_millisecond():
    for sr in (16000, 48000):
        truth = [2.0, 37.4567]
        events = find_sync(scene(sr, 45, truth), sr)
        assert len(events) == 2
        assert max(abs(e["t"] - t) for e, t in zip(events, truth)) < 0.0005


def test_vocal_clicks_are_not_beeps():
    sr = 16000
    clicks = np.arange(1.0, 19.0, 60 / 72)
    assert find_sync(scene(sr, 20, [], clicks=clicks), sr) == []
    events = find_sync(scene(sr, 20, [5.0], clicks=clicks), sr)
    assert len(events) == 1 and abs(events[0]["t"] - 5.0) < 0.001


def test_fit_recovers_offset_and_drift():
    d = [1.0, 61.0]
    a, b = 1 + 40e-6, -12.345
    fit = fit_clock([(x, a * x + b) for x in d])
    assert abs(fit["drift_ppm"] - 40) < 0.01 and abs(fit["b"] - b) < 1e-6


def test_match_tolerates_extra_detection():
    pairs = match_events([0.5, 3.0, 63.0], [10.5, 73.0])  # device heard one extra
    assert pairs == [(0.5, 10.5), (63.0, 73.0)]


def test_align_end_to_end(tmp_path):
    # laptop: 16 kHz mic, beeps at session t_s 1.0 and 61.0, sample 0 at t_s = 0.2
    sr_l, t_first = 16000, 0.2
    beeps_master = [1.0, 61.0]
    x_l = scene(sr_l, 63, [b - t_first for b in beeps_master], seed=1)
    session = tmp_path / "session"
    session.mkdir()
    write_wav(session / "audio.wav", x_l, sr_l)
    with open(session / "audio_blocks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["first_sample", "t_s", "status"])
        rng = np.random.default_rng(2)
        for n in range(0, x_l.size, 160):  # callback jitter: always late, 0-4 ms
            w.writerow([n, f"{t_first + n / sr_l + rng.uniform(0, 0.004):.6f}", ""])
    (session / "meta.json").write_text(json.dumps({"audio_input_latency_s": 0.0}))

    # phone: 48 kHz, started 7.3 s before the session, clock runs 50 ppm fast
    sr_p, drift = 48000, 50e-6
    dev_times = [(b + 7.3) * (1 + drift) for b in beeps_master]
    x_p = scene(sr_p, 75, dev_times, seed=3, gain=0.15)
    write_wav(tmp_path / "phone.wav", x_p, sr_p)

    r = align(session, tmp_path / "phone.wav", "phone")
    assert r["n_pairs"] == 2
    for d, m in zip(dev_times, beeps_master):
        assert abs(r["a"] * d + r["b"] - m) < 0.002
    assert abs(r["drift_ppm"] + 50) < 10
    assert (session / "sync_phone.json").exists()


def test_pattern_duration_matches_signal():
    sr = 48000
    assert abs(make_sync_signal(sr).size / sr - PATTERN_DURATION_S) < 2 / sr


def test_clicks_fix_unheard_beep(tmp_path):
    """Laptop mic cancels its own beep; only request times are known, and the
    speaker adds 45 ms. Shared tongue clicks must recover the true mapping."""
    sr_l, t_first, spk = 16000, 0.2, 0.045
    requests = [1.0, 61.0]
    clicks = [1.6, 2.1, 3.3, 57.2, 58.5, 59.0]  # uneven, after start / before stop
    x_l = scene(sr_l, 63, [], seed=4, noise=0.002, clicks=[c - t_first for c in clicks])
    x_l *= 0.05  # quiet laptop mic
    session = tmp_path / "s"
    session.mkdir()
    write_wav(session / "audio.wav", x_l, sr_l)
    with open(session / "audio_blocks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["first_sample", "t_s", "status"])
        for n in range(0, x_l.size, 160):
            w.writerow([n, f"{t_first + n / sr_l:.6f}", ""])
    with open(session / "sync_beeps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "t_s"])
        w.writerow(["start", requests[0]])
        w.writerow(["stop", requests[1]])
    (session / "meta.json").write_text(json.dumps({"audio_input_latency_s": 0.0}))

    sr_p, off, drift = 48000, 7.3, 30e-6
    to_dev = lambda t: (t + off) * (1 + drift)  # noqa: E731
    x_p = scene(sr_p, 75, [to_dev(r + spk) for r in requests], seed=5, gain=0.15,
                clicks=[to_dev(c) for c in clicks])
    write_wav(tmp_path / "phone.wav", x_p, sr_p)

    r = align(session, tmp_path / "phone.wav", "phone")
    assert r["sound_refinement"]["n_good"] == 2
    for c in clicks:
        assert abs(r["a"] * to_dev(c) + r["b"] - c) < 0.002  # beep alone would be ~45 ms off
    beep = r["beep_fit"]
    assert abs(beep["a"] * to_dev(clicks[0]) + beep["b"] - clicks[0]) > 0.03
