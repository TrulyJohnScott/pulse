"""Beat times from a band-passed pulse, and heart rate from beats or from the spectrum."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .signal import HR_BAND


def subsample_peaks(t, x, idx):
    """Sub-frame peak times: the vertex of a parabola through each peak sample and its neighbours.

    A 30 fps camera otherwise puts every beat on a 33 ms grid; against the Apple Watch this
    cut beat-interval disagreement by about a quarter. t must be evenly spaced.
    """
    t, x, idx = np.asarray(t, float), np.asarray(x, float), np.asarray(idx, int)
    out = t[idx].copy()
    if len(t) < 3 or len(idx) == 0:
        return out
    dt = t[1] - t[0]
    inner = (idx > 0) & (idx < len(x) - 1)
    k = idx[inner]
    y0, y1, y2 = x[k - 1], x[k], x[k + 1]
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(den < 0, 0.5 * (y0 - y2) / den, 0.0)
    out[inner] = t[k] + np.clip(d, -0.5, 0.5) * dt
    return out


def find_peaks(x, min_distance: int, prominence: float):
    """Indices of local maxima at least `min_distance` samples apart with at least `prominence`.

    scipy.signal.find_peaks with the two arguments this project uses; the TypeScript port
    re-implements exactly this.
    """
    pk, _ = sps.find_peaks(np.asarray(x, float), distance=max(1, int(min_distance)), prominence=prominence)
    return pk


def detect_beats(t, x, fs: float, subframe: bool = True, max_hz: float = HR_BAND[1], prominence_sd: float = 0.3,
                 adaptive: bool = False):
    """Systolic peaks of a band-passed pulse: one time per heartbeat.

    A peak must stand out by 0.3 standard deviations and be at least one period at max_hz
    from the next (the PulseWizard baseline). With `adaptive` the minimum gap is also 0.6 of the beat
    period found in the spectrum, which stops the dicrotic bump ~0.3 s after each beat, or
    noise on a face, from counting as a second beat.
    """
    x = np.asarray(x, float)
    gap = fs / max_hz
    if adaptive and len(x) >= 4 * fs:
        f0 = spectral_rate(x, fs)
        if np.isfinite(f0) and f0 > 0:
            gap = max(gap, 0.6 * fs / f0)
    pk = find_peaks(x, int(gap), prominence_sd * np.std(x))
    return subsample_peaks(t, x, pk) if subframe else np.asarray(t, float)[pk]


def rate_from_beats(beats):
    """Mean heart rate (bpm) over a run of beats: (n - 1) intervals over their span."""
    b = np.asarray(beats, float)
    return float(60.0 * (len(b) - 1) / (b[-1] - b[0])) if len(b) >= 2 and b[-1] > b[0] else float("nan")


def instantaneous_bpm(beats):
    """(mid-times, bpm) for every beat-to-beat interval."""
    b = np.asarray(beats, float)
    ibi = np.diff(b)
    return (b[1:] + b[:-1]) / 2, 60.0 / ibi


def spectral_rate(x, fs: float, band=HR_BAND):
    """Dominant frequency (Hz) inside `band`, from a Hann-windowed, 8x zero-padded periodogram."""
    x = sps.detrend(np.asarray(x, float)) * np.hanning(len(x))
    n = int(2 ** np.ceil(np.log2(len(x) * 8)))
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(np.fft.rfft(x, n)) ** 2
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(p[m])]) if m.any() else float("nan")


def _windows(t, win_s, step_s):
    t = np.asarray(t, float)
    starts = np.arange(t[0], t[-1] - win_s + 1e-9, step_s)
    return [(s, (t >= s) & (t < s + win_s)) for s in starts]


def windowed_hr(t, x, fs: float, win_s: float = 12.0, step_s: float = 6.0):
    """(centres, bpm): heart rate from the spectrum, one estimate per sliding window."""
    x = np.asarray(x, float)
    c, b = [], []
    for s, m in _windows(t, win_s, step_s):
        if m.sum() > fs * win_s * 0.5:
            c.append(s + win_s / 2)
            b.append(spectral_rate(x[m], fs) * 60)
    return np.array(c), np.array(b)


def windowed_beat_hr(beats, t0: float, t1: float, win_s: float = 12.0, step_s: float = 6.0):
    """(centres, bpm) from beat times on the same windows as windowed_hr (for the watch)."""
    b = np.asarray(beats, float)
    c, r = [], []
    for s in np.arange(t0, t1 - win_s + 1e-9, step_s):
        sel = b[(b >= s) & (b < s + win_s)]
        c.append(s + win_s / 2)
        r.append(rate_from_beats(sel) if len(sel) >= 3 else np.nan)
    return np.array(c), np.array(r)


def window_quality(t, x, fs: float, win_s: float = 12.0, step_s: float = 6.0):
    """(centres, q): share of in-band power within 0.1 Hz of the spectral peak or its harmonic.

    Near 1: one clean rhythm. Near 0: noise spread across the band (motion, lost contact).
    """
    x = np.asarray(x, float)
    c, q = [], []
    for s, m in _windows(t, win_s, step_s):
        if m.sum() <= fs * win_s * 0.5:
            continue
        seg = sps.detrend(x[m]) * np.hanning(m.sum())
        n = int(2 ** np.ceil(np.log2(len(seg) * 8)))
        f = np.fft.rfftfreq(n, 1 / fs)
        p = np.abs(np.fft.rfft(seg, n)) ** 2
        band = (f >= HR_BAND[0]) & (f <= HR_BAND[1])
        f0 = f[band][np.argmax(p[band])]
        near = band & ((np.abs(f - f0) <= 0.1) | (np.abs(f - 2 * f0) <= 0.1))
        c.append(s + win_s / 2)
        q.append(float(p[near].sum() / (p[band].sum() + 1e-20)))
    return np.array(c), np.array(q)


def acf_rate(x, fs: float, lo_s: float = 0.33, hi_s: float = 1.5):
    """Heart rate from how a stretch of signal repeats itself (autocorrelation), or None.

    Used for faces, whose single peaks are too noisy to count. Takes the first strong
    repeat (>= 0.6 of the best and > 0.2) so a two-beat lag isn't mistaken for one beat,
    refined between samples with a parabola. Returns {"bpm", "ac"}.
    """
    x = np.asarray(x, float)
    lo, hi = max(2, int(round(lo_s * fs))), int(round(hi_s * fs))
    if len(x) < hi + 10:
        return None

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / d) if d else 0.0

    ac = np.array([corr(x[:-L], x[L:]) for L in range(lo, hi + 1)])
    j = int(np.argmax(ac))
    k = j
    for i in range(1, len(ac) - 1):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] >= 0.6 * ac[j] and ac[i] > 0.2:
            k = i
            break
    if k == 0 or k == len(ac) - 1:
        return None
    den = ac[k - 1] - 2 * ac[k] + ac[k + 1]
    d = 0.5 * (ac[k - 1] - ac[k + 1]) / den if den else 0.0
    return {"bpm": 60.0 / ((lo + k + d) / fs), "ac": float(ac[k])}
