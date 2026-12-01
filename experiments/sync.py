"""Put other devices on the laptop's clock using a coded sync beep.

The capture app plays SYNC_PATTERN from the laptop speaker at recording start and
stop. The laptop mic records it (so its true arrival time is known on the
laptop's perf_counter clock), and any other recorder in the room (iPhone video,
iPhone audio logger) records it too. Matching the beeps gives, per device,

    t_master = a * t_device + b        (t_master = session t_s, seconds)

with `a` absorbing clock drift (two or more beeps) and `b` the offset.

CLI
  uv run python sync.py find FILE                      list sync beeps in an audio/video file
  uv run python sync.py align SESSION_DIR FILE --name iphone
                                                        fit FILE's clock onto the session clock,
                                                        write SESSION_DIR/sync_iphone.json

Non-WAV inputs (.mov, .mp4, .m4a, ...) are converted with ffmpeg, which must be on PATH.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

# Three 100 ms up-sweeps (1 -> 4 kHz) at uneven offsets: a sharp, unambiguous
# matched-filter peak that a vocal "tsk", speech or a tap will not imitate.
SYNC_PATTERN = {
    "sweep_offsets_s": [0.0, 0.30, 0.75],
    "sweep_duration_s": 0.10,
    "f_start_hz": 1000.0,
    "f_end_hz": 4000.0,
}
PATTERN_DURATION_S = SYNC_PATTERN["sweep_offsets_s"][-1] + SYNC_PATTERN["sweep_duration_s"]


def make_sync_signal(sr: int, amplitude: float = 0.5) -> np.ndarray:
    """The sync pattern sampled at `sr`; sample 0 is the pattern's reference time."""
    p = SYNC_PATTERN
    n_total = int(round(PATTERN_DURATION_S * sr)) + 1
    out = np.zeros(n_total)
    n = int(round(p["sweep_duration_s"] * sr))
    t = np.arange(n) / sr
    k = (p["f_end_hz"] - p["f_start_hz"]) / p["sweep_duration_s"]
    sweep = np.sin(2 * np.pi * (p["f_start_hz"] * t + 0.5 * k * t ** 2))
    taper = np.ones(n)
    edge = max(1, int(0.005 * sr))  # 5 ms raised-cosine edges, no clicks
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(edge) / edge)
    taper[:edge], taper[-edge:] = ramp, ramp[::-1]
    for off in p["sweep_offsets_s"]:
        i = int(round(off * sr))
        out[i:i + n] += sweep * taper
    return amplitude * out


def find_sync(x: np.ndarray, sr: int, min_score: float = 0.35, max_events: int = 20) -> list[dict]:
    """Locate sync patterns in mono audio `x` by normalized matched filtering.

    Returns [{"t": seconds from the first sample, "score": 0..1}] sorted by time.
    The score is the normalized cross-correlation (1 = exact copy).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    tmpl = make_sync_signal(sr, amplitude=1.0)
    m = tmpl.size
    if x.size < m:
        return []
    nfft = 1 << int(np.ceil(np.log2(x.size + m)))
    corr = np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(tmpl, nfft)), nfft)[: x.size - m + 1]
    csum = np.concatenate([[0.0], np.cumsum(x ** 2)])
    local_energy = csum[m:] - csum[:-m]
    score = corr / (np.linalg.norm(tmpl) * np.sqrt(np.maximum(local_energy, 1e-20)))
    score = np.where(local_energy > 1e-12, score, 0.0)

    events = []
    work = score.copy()
    for _ in range(max_events):
        i = int(np.argmax(work))
        if work[i] < min_score:
            break
        # parabolic interpolation on the raw correlation for sub-sample timing
        frac = 0.0
        if 0 < i < corr.size - 1:
            y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
            denom = y0 - 2 * y1 + y2
            if denom < 0:
                frac = 0.5 * (y0 - y2) / denom
        events.append({"t": (i + frac) / sr, "score": float(score[i])})
        work[max(0, i - m): i + m] = -np.inf
    return sorted(events, key=lambda e: e["t"])


def match_events(device_t: list[float], master_t: list[float], tol: float = 0.05) -> list[tuple[float, float]]:
    """Pair device and master beep times, tolerating missed or extra detections.

    Tries every candidate offset (master - device) and keeps the one that pairs
    the most beeps within `tol` seconds.
    """
    best: list[tuple[float, float]] = []
    for d0 in device_t:
        for m0 in master_t:
            off = m0 - d0
            pairs, used = [], set()
            for d in device_t:
                j = int(np.argmin([abs(m - (d + off)) if k not in used else np.inf
                                   for k, m in enumerate(master_t)]))
                if j not in used and abs(master_t[j] - (d + off)) <= tol:
                    pairs.append((d, master_t[j]))
                    used.add(j)
            if len(pairs) > len(best):
                best = pairs
    return sorted(best)


def fit_clock(pairs: list[tuple[float, float]]) -> dict:
    """Fit t_master = a * t_device + b. One pair gives offset only (a = 1)."""
    if not pairs:
        raise ValueError("no matched sync beeps")
    d = np.array([p[0] for p in pairs])
    m = np.array([p[1] for p in pairs])
    if len(pairs) == 1 or np.ptp(d) < 1.0:
        a, b = 1.0, float(np.mean(m - d))
    else:
        a, b = (float(v) for v in np.polyfit(d, m, 1))
    resid = m - (a * d + b)
    return {"a": a, "b": b, "drift_ppm": (a - 1) * 1e6, "n_pairs": len(pairs),
            "residuals_ms": [round(float(r) * 1e3, 3) for r in resid],
            "drift_estimated": bool(len(pairs) > 1 and np.ptp(d) >= 1.0)}


# ---------- file helpers ----------

def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Mono float audio from a WAV, or from any media file via ffmpeg."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            return _read_wav(path)
        except wave.Error:
            pass  # e.g. float WAV: let ffmpeg convert it
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(f"{path.name}: need ffmpeg on PATH to read this format")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "audio.wav"
        # -map 0:a:0 = first audio track; keep native rate; mono 16-bit
        subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                        "-c:a", "pcm_s16le", str(out)], check=True)
        return _read_wav(out)


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: "<i2", 4: "<i4"}.get(width)
    if dtype is None:
        raise wave.Error(f"unsupported sample width {width}")
    x = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if width == 1:
        x = (x - 128) / 128
    else:
        x /= float(2 ** (8 * width - 1))
    return x.reshape(-1, ch).mean(axis=1), sr


def laptop_sample_clock(session_dir: Path, sr: int) -> tuple[float, float]:
    """Map laptop WAV sample index -> session t_s as t = t_first + n * sec_per_sample.

    audio_blocks.csv stamps each block on callback arrival, which can only be
    late, never early, so the intercept follows the lower edge of the residuals
    (5th percentile) rather than the mean. The slope (sample clock rate on the
    laptop clock) comes from a least-squares fit across the whole recording.
    """
    rows = list(csv.DictReader(open(session_dir / "audio_blocks.csv", newline="")))
    n = np.array([float(r["first_sample"]) for r in rows])
    t = np.array([float(r["t_s"]) for r in rows])
    if n.size < 2:
        return (float(t[0]) if t.size else 0.0), 1.0 / sr
    slope, _ = np.polyfit(n, t, 1)
    t_first = float(np.percentile(t - slope * n, 5))
    return t_first, float(slope)


def master_beeps(session_dir: Path) -> tuple[list[dict], dict]:
    """Sync beeps found in the session's own mic recording, on the session clock."""
    meta = json.loads((session_dir / "meta.json").read_text())
    x, sr = read_audio(session_dir / "audio.wav")
    t_first, sps = laptop_sample_clock(session_dir, sr)
    latency = float(meta.get("audio_input_latency_s") or 0.0)
    events = []
    for e in find_sync(x, sr):
        t = t_first + e["t"] * sr * sps - latency
        events.append({"t_s": t, "score": e["score"]})
    info = {"laptop_mic_latency_correction_s": latency,
            "laptop_audio_ms_per_s_drift": round((sps * sr - 1) * 1e3, 4)}
    return events, info


def onset_envelope(x: np.ndarray, sr: int, rate: int = 1000) -> np.ndarray:
    """Onset strength at `rate` Hz: rises of the log loudness in 0.5-6 kHz.

    Log-difference makes it level-invariant, so a quiet laptop mic and a loud
    phone mic produce comparable peaks for the same click or whistle.
    """
    from scipy import signal

    hi = min(6000.0, 0.45 * sr)
    sos = signal.butter(4, (500.0, hi), btype="band", fs=sr, output="sos")
    y = np.abs(signal.sosfilt(sos, x))
    hop = max(1, int(round(sr / rate)))
    n = y.size // hop
    env = y[: n * hop].reshape(n, hop).mean(axis=1)
    env = np.convolve(env, np.ones(3) / 3, mode="same")
    log = np.log(env + 1e-6 * (env.max() + 1e-12))
    return np.maximum(np.diff(log, prepend=log[0]), 0.0)


def refine_with_sounds(session_dir: Path, x_dev: np.ndarray, sr_dev: int, coarse: dict,
                       hints: list[float], window_s: float = 15.0, max_lag_s: float = 0.3) -> dict:
    """Refine a coarse device -> session fit with sounds both mics heard
    (tongue clicks, whistles, claps) near each hint time.

    For each hint, the device's onset envelope is mapped through the coarse fit
    onto the session clock and cross-correlated with the laptop mic's envelope
    over +-max_lag_s. The peak lag corrects the coarse mapping at that moment.
    """
    rate = 1000
    x_m, sr_m = read_audio(session_dir / "audio.wav")
    meta = json.loads((session_dir / "meta.json").read_text())
    t_first, sps = laptop_sample_clock(session_dir, sr_m)
    latency = float(meta.get("audio_input_latency_s") or 0.0)
    env_m = onset_envelope(x_m, sr_m, rate)
    t_m = t_first + (np.arange(env_m.size) * (sr_m / rate)) * sps - latency
    env_d = onset_envelope(x_dev, sr_dev, rate)
    t_d = np.arange(env_d.size) / rate
    a0, b0 = coarse["a"], coarse["b"]

    windows = []
    t_end = t_m[-1]
    for i, h in enumerate(sorted(hints)):
        # after the first hint (start), before the last (stop), centred otherwise
        if i == 0:
            lo, hi = h + PATTERN_DURATION_S + 0.1, h + PATTERN_DURATION_S + window_s  # skip the beep
        elif i == len(hints) - 1:
            lo, hi = h - window_s, h - 0.05
        else:
            lo, hi = h - window_s / 2, h + window_s / 2
        lo, hi = max(lo, t_m[0] + max_lag_s), min(hi, t_end - max_lag_s)
        if hi - lo < 2.0:
            continue
        grid = np.arange(lo, hi, 1 / rate)
        m = np.interp(grid, t_m, env_m)
        lag_n = int(max_lag_s * rate)
        ext = np.arange(lo - max_lag_s, hi + max_lag_s, 1 / rate)
        d = np.interp((ext - b0) / a0, t_d, env_d, left=0.0, right=0.0)
        m = m - m.mean()
        d = d - d.mean()
        # c[k] = sum m[n] * d[n + k]; k = 0 means device shifted by -max_lag_s
        c = np.correlate(d, m, mode="valid")[: 2 * lag_n + 1]
        if c.size < 3 or not np.any(c > 0):
            continue
        k = int(np.argmax(c))
        frac = 0.0
        if 0 < k < c.size - 1:
            den = c[k - 1] - 2 * c[k] + c[k + 1]
            if den < 0:
                frac = 0.5 * (c[k - 1] - c[k + 1]) / den
        lag = (k + frac) / rate - max_lag_s  # device events appear `lag` later than master
        others = np.concatenate([c[: max(0, k - 20)], c[k + 21:]])
        quality = float(c[k] / (others.max() if others.size and others.max() > 0 else 1e-12))
        corr = float(c[k] / (np.linalg.norm(m) * np.linalg.norm(d[k: k + m.size]) + 1e-12))
        t_center = 0.5 * (lo + hi)
        windows.append({"t_s": t_center, "lag_s": float(lag), "peak_ratio": quality, "corr": corr,
                        "t_device": (t_center + lag - b0) / a0})
    good = [w for w in windows if w["peak_ratio"] >= 1.5]  # peak clearly above any other lag
    out = {"windows": windows, "n_good": len(good)}
    if good:
        out.update(fit_clock([(w["t_device"], w["t_s"]) for w in good]))
    return out


def align(session_dir: Path, other: Path, name: str) -> dict:
    master, info = master_beeps(session_dir)
    if not master:
        # no laptop mic recording of the beep: fall back to the requested play times
        rows = list(csv.DictReader(open(session_dir / "sync_beeps.csv", newline="")))
        master = [{"t_s": float(r["t_s"]), "score": None} for r in rows]
        info["master_source"] = "sync_beeps.csv request times (no beep found in laptop audio)"
    else:
        info["master_source"] = "laptop mic recording"
    x, sr = read_audio(other)
    dev = find_sync(x, sr)
    pairs = match_events([e["t"] for e in dev], [e["t_s"] for e in master])
    fit = fit_clock(pairs)
    beep_fit = dict(fit)
    sounds = {"n_good": 0, "note": "laptop audio missing"}
    if (session_dir / "audio.wav").exists():
        sounds = refine_with_sounds(session_dir, x, sr, fit, [m for _, m in pairs])
        # use the sounds when the laptop never heard its own beep (request times only, speaker
        # delay unknown), or when they give at least as many anchors as the beeps did
        use_sounds = sounds["n_good"] and (not info["master_source"].startswith("laptop mic")
                                           or sounds["n_good"] >= fit["n_pairs"])
        if use_sounds:
            fit = {k: sounds[k] for k in ("a", "b", "drift_ppm", "n_pairs", "residuals_ms", "drift_estimated")}
            info["final_source"] = "shared sounds (tsks/whistles/claps) heard by both mics"
    info.setdefault("final_source", info["master_source"])
    result = {
        "device": name, "file": str(other),
        "mapping": "t_s (session clock) = a * t_device + b; t_device = seconds from the file's first audio sample",
        **fit, **info, "beep_fit": beep_fit, "sound_refinement": sounds,
        "device_beeps": dev, "master_beeps": master,
        "pairs": [{"t_device": d, "t_s": m} for d, m in pairs],
    }
    (session_dir / f"sync_{name}.json").write_text(json.dumps(result, indent=2))
    return result


# ---------- capture-side helpers ----------

def clock_pair(samples: int = 5) -> dict:
    """One (perf_counter, wall clock) pair; the tightest of a few bracketed reads."""
    best = None
    for _ in range(samples):
        p1 = time.perf_counter()
        w = time.time()
        p2 = time.perf_counter()
        if best is None or p2 - p1 < best[2]:
            best = ((p1 + p2) / 2, w, p2 - p1)
    return {"perf_counter": best[0], "unix_time": best[1], "read_uncertainty_s": best[2]}


class SyncBeeper:
    """Plays the sync pattern on the default output device (non-blocking)."""

    def __init__(self, samplerate: int = 48000) -> None:
        import sounddevice as sd  # lazy: tests and --no-audio runs need no device

        self.sd = sd
        self.sr = samplerate
        self.signal = make_sync_signal(samplerate).astype(np.float32)
        self.duration = self.signal.size / samplerate
        self.device = sd.query_devices(kind="output")["name"]

    def play(self) -> float:
        """Start playback; returns the perf_counter time the play was requested.

        Speaker latency makes the sound arrive later than this; the laptop mic
        recording, not this time, is the reference used by `align`.
        """
        t = time.perf_counter()
        self.sd.play(self.signal, self.sr)
        return t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find", help="list sync beeps in an audio/video file")
    f.add_argument("file", type=Path)
    a = sub.add_parser("align", help="fit another recording's clock onto a capture session's clock")
    a.add_argument("session_dir", type=Path)
    a.add_argument("file", type=Path)
    a.add_argument("--name", default="device", help="short device name for the output file")
    args = p.parse_args()
    if args.cmd == "find":
        x, sr = read_audio(args.file)
        events = find_sync(x, sr)
        for e in events:
            print(f"t = {e['t']:10.4f} s   score {e['score']:.2f}")
        if not events:
            print("no sync beeps found")
    else:
        r = align(args.session_dir, args.file, args.name)
        print(f"{r['n_pairs']} beeps matched  a = {r['a']:.9f}  b = {r['b']:.4f} s  "
              f"drift {r['drift_ppm']:.1f} ppm  residuals {r['residuals_ms']} ms")
        print(f"-> {args.session_dir / ('sync_' + args.name + '.json')}")


if __name__ == "__main__":
    main()
