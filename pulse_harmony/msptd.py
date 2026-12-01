"""MSPTD: Multi-Scale Peak and Trough Detection, a PPG beat detector with no amplitude threshold.

A Python port of `msptd_beat_detector.m` from the PPG-beats toolbox
(https://github.com/peterhcharlton/ppg-beats), which ranked it among the two best of 15 open-source
PPG beat detectors (Charlton et al., Physiol. Meas. 43 085007, 2022). The method is from
S. M. Bishop and A. Ercole, "Multi-scale peak and trough detection optimised for periodic and
quasi-periodic neuroscience data", Acta Neurochirurgica Supplement 126, 189-195, 2018, itself a
refinement of AMPD (Scholkmann et al., 2012).

Idea: a sample is a peak if it is higher than the samples k away on both sides, for every scale k
from 1 up to lambda, where lambda is the scale at which the most samples are local maxima. For a
pulse with period P samples, lambda lands near P / 2, so a peak is "the highest point within about
half a beat", found without any heart-rate setting or amplitude threshold.

Port notes: indices are 0-based; the original's optional downsampling is off in the original too
(do_ds = 0) and is left out. `tidy_beats` (not part of the fetched file) is taken to sort and
de-duplicate, as the original already does with unique().

Original code: MIT License, Copyright (c) 2022 Peter H. Charlton.
  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
  associated documentation files (the "Software"), to deal in the Software without restriction,
  including without limitation the rights to use, copy, modify, merge, publish, distribute,
  sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions: The above copyright notice and this
  permission notice shall be included in all copies or substantial portions of the Software.
  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
  NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
  NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
  OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
  CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps


def msptd_window(x) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Peaks and troughs of one window (0-based indices), plus the chosen scales lambda_max, lambda_min."""
    x = sps.detrend(np.asarray(x, float))       # remove the best-fit straight line
    n = len(x)
    L = int(np.ceil(n / 2)) - 1                 # largest scale
    if L < 1:
        return np.array([], int), np.array([], int), 0, 0
    m_max = np.zeros((L, n), bool)
    m_min = np.zeros((L, n), bool)
    for k in range(1, L + 1):                   # scale k: compare with the samples k away on both sides
        j = np.arange(k, n - k)
        m_max[k - 1, j] = (x[j] > x[j - k]) & (x[j] > x[j + k])
        m_min[k - 1, j] = (x[j] < x[j - k]) & (x[j] < x[j + k])
    lam_max = int(np.argmax(m_max.sum(1))) + 1  # the scale with the most local maxima (first, as MATLAB max)
    lam_min = int(np.argmax(m_min.sum(1))) + 1
    p = np.flatnonzero(m_max[:lam_max].all(0))  # a maximum at every scale up to lambda
    t = np.flatnonzero(m_min[:lam_min].all(0))
    return p, t, lam_max, lam_min


def msptd(sig, fs: float, win_s: float = 6.0, overlap: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """(peaks, onsets) as 0-based sample indices of a PPG with beats pointing up."""
    sig = np.asarray(sig, float)
    n = len(sig)
    ns = int(round(win_s * fs))                 # samples in a window (the original uses win_len*fs)
    if n <= ns:
        starts, ends = [0], [n - 1]
    else:
        off = int(round(ns * (1 - overlap)))
        starts = list(range(0, n - 1 - ns, off))     # MATLAB 1:off:len-ns, shifted to 0-based
        ends = [s + ns for s in starts]
        if ends[-1] < n - 1:                     # make the windows cover the whole signal
            starts.append(n - 1 - ns)
            ends.append(n - 1)
    tol = int(np.ceil(fs * 0.05))
    peaks, onsets = [], []
    for s, e in zip(starts, ends):
        w = sig[s:e + 1]                         # inclusive end, as in MATLAB
        p, t, _, _ = msptd_window(w)
        # move each to the highest (lowest) point within +-50 ms
        p = [_refine(w, c, tol, np.argmax) for c in p]
        t = [_refine(w, c, tol, np.argmin) for c in t]
        peaks += [c + s for c in p]
        onsets += [c + s for c in t]
    return np.unique(peaks).astype(int), np.unique(onsets).astype(int)


def _refine(w, c, tol, pick):
    lo, hi = max(0, c - tol), min(len(w), c + tol + 1)
    return int(lo + pick(w[lo:hi]))
