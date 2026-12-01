"""From camera colour means to a clean pulse waveform.

The chain every optical source goes through:

    colour means (B, G, R per frame)  ->  resample_uniform  ->  pulse_signal  ->  bandpass

A camera pulse is a brightness *dip*: blood absorbs light, so more blood means a darker
pixel. `pulse_signal(..., invert=True)` flips it so beats point up, like the watch's.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

HR_BAND = (0.7, 3.5)  # Hz: 42-210 bpm
FS = 30.0             # common grid for optical signals
METHODS = ("green", "red", "blue", "green-red", "pos", "chrom")


def resample_uniform(t, x, fs: float = FS):
    """Put irregularly timed samples on an even grid starting at t[0] (linear interpolation).

    Camera frames jitter by several ms and phones drop frames; filters and FFTs assume
    even spacing. x may be 1-D or (n, k).
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    if x.ndim == 1:
        return tu, np.interp(tu, t, x)
    return tu, np.column_stack([np.interp(tu, t, x[:, k]) for k in range(x.shape[1])])


def detrend_ma(x, fs: float, window_s: float = 1.5):
    """Subtract a centred moving average (slow drift: pressure, warming, lighting)."""
    x = np.asarray(x, float)
    w = max(1, int(round(window_s * fs)))
    k = np.ones(w) / w
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return x - np.convolve(pad, k, mode="valid")


def butter_bandpass_sos(fs: float, lo_hz: float = HR_BAND[0], hi_hz: float = HR_BAND[1], order: int = 3):
    """Second-order sections of a Butterworth band-pass (what the TypeScript port reproduces)."""
    return sps.butter(order, (lo_hz, hi_hz), btype="band", fs=fs, output="sos")


def bandpass(x, fs: float, lo_hz: float = HR_BAND[0], hi_hz: float = HR_BAND[1], order: int = 3):
    """Zero-phase Butterworth band-pass: forward then backward, so beats don't shift in time."""
    return sps.sosfiltfilt(butter_bandpass_sos(fs, lo_hz, hi_hz, order), np.asarray(x, float))


def _pct(c):
    return (c / (np.mean(c) + 1e-12) - 1.0) * 100.0


def _overlap_add(rgb, fs, win_s, combine):
    n = len(rgb)
    w = max(3, int(round(win_s * fs)))
    if n < w:
        return combine(rgb / (rgb.mean(0) + 1e-12))
    h = np.zeros(n)
    hann = np.hanning(w)
    for s in range(0, n - w + 1, max(1, w // 8)):
        c = rgb[s:s + w]
        p = combine(c / (c.mean(0) + 1e-12))
        h[s:s + w] += (p - p.mean()) * hann
    return h


def _pos(cn):
    """Plane-Orthogonal-to-Skin (Wang et al. 2017)."""
    r, g, b = cn[:, 0], cn[:, 1], cn[:, 2]
    s1, s2 = g - b, -2 * r + g + b
    return s1 + (s1.std() / (s2.std() + 1e-12)) * s2


def _chrom(cn):
    """CHROM (de Haan & Jeanne 2013)."""
    r, g, b = cn[:, 0], cn[:, 1], cn[:, 2]
    x, y = 3 * r - 2 * g, 1.5 * r + g - 1.5 * b
    return x - (x.std() / (y.std() + 1e-12)) * y


def pulse_signal(rgb, fs: float, method: str = "green", invert: bool = True):
    """Colour means (n, 3) as R, G, B -> one pulse trace in % of the level.

    Fingertip on a lens: red light passes through the tissue, so 'red' (or 'green' when red
    clips). Face: green is absorbed most by blood; POS and CHROM cancel brightness changes
    from motion and lighting and keep the colour change from blood.
    """
    rgb = np.asarray(rgb, float)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if method == "green":
        y = _pct(g)
    elif method == "red":
        y = _pct(r)
    elif method == "blue":
        y = _pct(b)
    elif method == "green-red":
        y = _pct(g) - _pct(r)
    elif method == "pos":
        y = _overlap_add(rgb, fs, 1.6, _pos) * 100.0
    elif method == "chrom":
        y = _overlap_add(rgb, fs, 1.6, _chrom) * 100.0
    else:
        raise KeyError(method)
    # every method comes out "up = brighter"; a beat is a dip, so flip it to point up
    return -y if invert else y
