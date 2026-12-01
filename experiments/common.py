"""Helpers the experiment scripts share: camera capture, the reference beats, folding and spectra.

Collected from the original analysis scripts (analyze_pilot, ppg_capture, face_tune, face_lab) when they were
retired on 2026-11-29.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt

# ---------------------------------------------------------------- from analyze_pilot.py
HR_BAND = (0.7, 3.5)  # Hz, 42-210 bpm


def subsample_peaks(t, x, idx):
    """Sub-sample peak times: fit a parabola through the peak sample and its two neighbours
    and return the time of its vertex. A 30 fps camera otherwise puts every peak on a 33 ms
    grid; against the Apple Watch this cut beat-interval disagreement by about a quarter.
    t must be uniformly sampled. Peaks at either end of the signal stay on the grid."""
    t, x, idx = np.asarray(t, float), np.asarray(x, float), np.asarray(idx, int)
    out = t[idx].copy()
    if len(t) < 3:
        return out
    dt = t[1] - t[0]
    inner = (idx > 0) & (idx < len(x) - 1)
    k = idx[inner]
    y0, y1, y2 = x[k - 1], x[k], x[k + 1]
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(den < 0, 0.5 * (y0 - y2) / den, 0.0)  # den < 0: a real maximum
    out[inner] = t[k] + np.clip(d, -0.5, 0.5) * dt
    return out


# ---------------------------------------------------------------- from ppg_capture.py
PROP_NAMES = [
    "CAP_PROP_FRAME_WIDTH",
    "CAP_PROP_FRAME_HEIGHT",
    "CAP_PROP_FPS",
    "CAP_PROP_FOURCC",
    "CAP_PROP_AUTO_EXPOSURE",
    "CAP_PROP_EXPOSURE",
    "CAP_PROP_GAIN",
    "CAP_PROP_AUTO_WB",
    "CAP_PROP_WB_TEMPERATURE",
    "CAP_PROP_AUTOFOCUS",
    "CAP_PROP_FOCUS",
    "CAP_PROP_BRIGHTNESS",
    "CAP_PROP_CONTRAST",
    "CAP_PROP_SATURATION",
    "CAP_PROP_BACKLIGHT",
]
PROPS = {n: getattr(cv2, n) for n in PROP_NAMES if hasattr(cv2, n)}


def read_props(cap: cv2.VideoCapture) -> dict[str, float]:
    return {n: float(cap.get(v)) for n, v in PROPS.items()}


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index} with DirectShow")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def set_auto(cap: cv2.VideoCapture) -> None:
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)


def lock_processing(cap: cv2.VideoCapture) -> dict:
    """Freeze exposure, gain, white balance and focus at their current values.

    Drivers differ in what they honor, so every request is read back and
    reported; the settings dialog ('s') is the fallback when a control sticks.
    """
    before = read_props(cap)
    requests = [
        ("CAP_PROP_AUTO_EXPOSURE", 0.25),  # manual (DirectShow/V4L convention)
        ("CAP_PROP_EXPOSURE", before.get("CAP_PROP_EXPOSURE")),
        ("CAP_PROP_GAIN", before.get("CAP_PROP_GAIN")),
        ("CAP_PROP_AUTO_WB", 0),
        ("CAP_PROP_WB_TEMPERATURE", before.get("CAP_PROP_WB_TEMPERATURE")),
        ("CAP_PROP_AUTOFOCUS", 0),
        ("CAP_PROP_FOCUS", before.get("CAP_PROP_FOCUS")),
        ("CAP_PROP_BACKLIGHT", 0),
    ]
    results = {}
    for name, value in requests:
        if name not in PROPS or value is None:
            continue
        ok = bool(cap.set(PROPS[name], value))
        results[name] = {"requested": value, "set_returned": ok}
    after = read_props(cap)
    for name in results:
        results[name]["read_back"] = after.get(name)
    return {"before": before, "after": after, "requests": results}


class ThreadedWriter:
    """Encode video on a background thread so lossless encoding (~20 ms/frame) does not slow
    the 30 fps capture loop. Frames are copied into a queue; if the encoder falls behind by
    more than ~10 s, frames are dropped and counted (never silently)."""

    def __init__(self, writer: cv2.VideoWriter, max_queue: int = 300) -> None:
        import queue
        import threading

        self.writer = writer
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.written = 0
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            img = self.q.get()
            if img is None:
                break
            self.writer.write(img)
            self.written += 1

    def write(self, img) -> None:
        try:
            self.q.put_nowait(img.copy())
        except Exception:
            self.dropped += 1

    def release(self) -> None:
        self.q.put(None)
        self.thread.join()
        self.writer.release()


# ---------------------------------------------------------------- from face_tune.py
FS = 30.0


def spectrum(s: np.ndarray, nfft: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    spec = np.abs(np.fft.rfft(s * np.hanning(len(s)), nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1 / FS) * 60, spec  # bpm, power


class Reference:
    """The pulse we already know: beat times (finger, watch, spacebar taps) or a fixed rate."""

    def __init__(self, beats=None, bpm: float = 0.0, label: str = "") -> None:
        self.beats = None if beats is None else np.asarray(sorted(beats), float)
        self.bpm = bpm
        self.label = label

    def _has_beats(self) -> bool:
        return self.beats is not None and len(self.beats) >= 4

    def ok(self) -> bool:
        return self._has_beats() or self.bpm > 0

    def phase(self, t) -> np.ndarray:
        """Pulse phase in radians: 2 pi per beat, linear between beats. NaN in gaps (a missing
        beat) and outside the beats, except up to one beat past the last (live taps)."""
        t = np.asarray(t, float)
        if self._has_beats():
            b = self.beats
            ibi = np.diff(b)
            med = float(np.median(ibi))
            ph = np.interp(t, b, np.arange(len(b)), left=np.nan, right=np.nan)
            k = np.searchsorted(b, t) - 1
            inside = (k >= 0) & (k < len(ibi))
            gap = np.zeros(len(t), bool)
            gap[inside] = (ibi[k[inside]] > 1.7 * med) | (ibi[k[inside]] < 0.5 * med)
            ph[gap] = np.nan
            after = (t > b[-1]) & (t - b[-1] < 1.5 * med)
            ph[after] = len(b) - 1 + (t[after] - b[-1]) / med
            return 2 * np.pi * ph
        if self.bpm > 0:
            return 2 * np.pi * self.bpm / 60 * t
        return np.full(len(t), np.nan)

    def hr(self, t0: float, t1: float) -> float:
        if self._has_beats():
            return reference_hr(self.beats, t0, t1)
        return self.bpm if self.bpm > 0 else float("nan")


def fold(
    s: np.ndarray, phi: np.ndarray, bins: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Beat-synchronous average: mean of s per phase bin. Returns (template, bin of each sample)."""
    ok = np.isfinite(phi)
    bi = np.zeros(len(s), int)
    bi[ok] = (np.mod(phi[ok], 2 * np.pi) / (2 * np.pi) * bins).astype(int) % bins
    cnt = np.bincount(bi[ok], minlength=bins)
    tmpl = np.bincount(bi[ok], s[ok], minlength=bins) / np.maximum(cnt, 1)
    return tmpl - tmpl.mean(), bi


def load_reference(session: Path) -> tuple[np.ndarray, str] | None:
    for rel, label in (
        ("golden/iphone_finger_peaks.csv", "iPhone finger"),
        ("golden/watch_beats.csv", "Watch"),
        ("watch_beats.csv", "Watch"),
    ):
        path = session / rel
        if path.exists():
            rows = list(csv.DictReader(open(path, newline="")))
            if len(rows) > 10:
                return np.array(sorted(float(r["t_s"]) for r in rows)), label
    return None


def reference_hr(beats: np.ndarray, t0: float, t1: float) -> float:
    """Median-interval HR in [t0, t1]; NaN when the beats there are too few or irregular."""
    b = beats[(beats >= t0) & (beats <= t1)]
    if len(b) < 4:
        return float("nan")
    ibi = np.diff(b)
    med = float(np.median(ibi))
    if (b[-1] - b[0]) < 0.6 * (t1 - t0) or np.percentile(ibi, 75) - np.percentile(
        ibi, 25
    ) > 0.2 * med:
        return float("nan")
    return 60.0 / med


# ---------------------------------------------------------------- from face_lab.py
LO, HI = 50.0, 150.0  # bpm: the heart-rate search range


def bp(x, lo=0.7, hi=3.5, order=3):
    sos = butter(order, [lo, hi], "band", fs=FS, output="sos")
    return sosfiltfilt(sos, x - np.mean(x), axis=0)


def m_fft(x):
    f, spec = spectrum(x, 8192)
    band = (f >= LO) & (f <= HI)
    return float(f[band][np.argmax(spec[band])])


def load(session: Path) -> dict:
    rows = list(csv.DictReader(open(session / "frames.csv", newline="")))
    t = np.array([float(r["t_s"]) for r in rows])
    get = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    roi = np.stack([get("roi_r"), get("roi_g"), get("roi_b")], 1)
    full = np.stack([get("full_r"), get("full_g"), get("full_b")], 1)
    box = np.stack([get("roi_x0"), get("roi_y0"), get("roi_x1"), get("roi_y1")], 1)
    sat = get("roi_saturated_frac")
    tu = np.arange(t[0], t[-1], 1 / FS)
    I = lambda a: np.stack([np.interp(tu, t, a[:, i]) for i in range(a.shape[1])], 1)  # noqa: E731
    d = {
        "t": tu,
        "roi": I(roi),
        "full": I(full),
        "box": I(box),
        "sat": np.interp(tu, t, sat),
    }
    meta = json.loads((session / "meta.json").read_text())
    d["unix_t0"] = meta.get("unix_time_at_t0")
    g = session / "golden"
    if (g / "iphone_finger_ppg.csv").exists():
        fr = list(csv.DictReader(open(g / "iphone_finger_ppg.csv", newline="")))
        d["finger_t"] = np.array([float(r["t_s"]) for r in fr])
        d["finger_raw"] = np.array([float(r["red_raw"]) for r in fr])
        d["finger"] = np.interp(tu, d["finger_t"], [float(r["pulse_bp"]) for r in fr])
        d["finger_level"] = np.interp(tu, d["finger_t"], d["finger_raw"])
        d["finger_peaks"] = np.array(
            [
                float(r["t_s"])
                for r in csv.DictReader(open(g / "iphone_finger_peaks.csv"))
            ]
        )
    for p in (g / "watch_beats.csv", session / "watch_beats.csv"):
        if p.exists():
            d["watch_beats"] = np.array(
                [float(r["t_s"]) for r in csv.DictReader(open(p))]
            )
            break
    return d


def covariates(d: dict) -> dict:
    """Per-sample nuisance signals: head motion, distance (box size), lighting."""
    box = d["box"]
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    size = np.sqrt((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]))
    speed = np.hypot(np.gradient(cx), np.gradient(cy)) * FS  # px/s
    bright = d["full"].mean(1)
    light_rel = bp(bright / bright.mean(), 0.05, 5.0, 2)  # relative lighting flicker
    roi_level = d["roi"][:, 1]
    cov = {
        "motion_px_s": speed,
        "dx": cx - np.median(cx),
        "dy": cy - np.median(cy),
        "box_size_px": size,
        "light_change": light_rel,
        "roi_green_level": roi_level,
        "saturation": d["sat"],
    }
    if "finger_level" in d:
        cov["finger_level"] = d["finger_level"]
    return cov
