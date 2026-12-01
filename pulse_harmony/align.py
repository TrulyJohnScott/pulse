"""Putting sensors on one clock.

Each device keeps its own clock. Two steps line them up:

1. `clock_fit`: a linear map device -> master from shared events (a beep heard by both).
2. `refine_offset` / `lock_alignment`: slide one device's beats until they lock onto the
   other's. Heartbeats are nearly periodic, so a shift of one whole beat also fits; the
   natural speeding up and slowing down of the heart with breathing is what makes the
   true offset unique (`interval_correlation`).

`xcorr_lag` does the same for two continuous waveforms.
"""

from __future__ import annotations

import numpy as np


def clock_fit(device_t, master_t, tol_s: float = 0.05) -> dict:
    """Fit master = a * device + b from paired events, dropping the worst pair while it is off by more than tol_s.

    Returns {"a", "b", "drift_ppm", "residual_ms", "n_used"}. With one pair, or all events
    within 1 s of each other, drift can't be estimated and a = 1.
    """
    d, m = np.asarray(device_t, float), np.asarray(master_t, float)
    if len(d) == 0:
        raise ValueError("no shared events")
    keep = np.ones(len(d), bool)

    def fit(k):
        dd, mm = d[k], m[k]
        if len(dd) >= 2 and np.ptp(dd) > 1.0:
            return tuple(np.polyfit(dd, mm, 1))
        return 1.0, float(np.median(mm - dd))

    a, b = fit(keep)
    # drop the worst pair, one at a time, while it is off by more than tol_s
    while keep.sum() > 2:
        res = np.where(keep, np.abs(m - (a * d + b)), -1.0)
        worst = int(np.argmax(res))
        if res[worst] <= tol_s:
            break
        keep[worst] = False
        a, b = fit(keep)
    res = (m - (a * d + b))[keep]
    return {"a": float(a), "b": float(b), "drift_ppm": float((a - 1) * 1e6),
            "residual_ms": float(np.sqrt(np.mean(res ** 2)) * 1e3), "n_used": int(keep.sum())}


def _nearest(pk, e):
    j = np.clip(np.searchsorted(pk, e), 1, len(pk) - 1)
    return np.where(np.abs(pk[j] - e) < np.abs(pk[j - 1] - e), pk[j], pk[j - 1])


def refine_offset(events_t, peaks_t, search_s: float = 2.0, step_s: float = 0.002):
    """Shift `events_t` by the offset that gives the most consistent gap to the nearest peak.

    Score = mean |gap - median gap|. `ambiguity` = best score / best score at least 0.4 beat
    away: near 1 means a one-beat shift fits about as well (ambiguous), small means clear.
    Returns {"offset_s", "jitter_ms", "ambiguity", "beat_period_s"} or None.
    """
    ev, pk = np.asarray(events_t, float), np.asarray(peaks_t, float)
    if len(ev) < 5 or len(pk) < 5:
        return None
    rr = float(np.median(np.diff(pk)))
    offs = np.arange(-search_s, search_s + step_s / 2, step_s)
    scores = np.full(offs.size, np.inf)
    delays = np.zeros(offs.size)
    for i, off in enumerate(offs):
        e = ev + off
        e = e[(e > pk[0]) & (e < pk[-1])]
        if len(e) < 5:
            continue
        d = _nearest(pk, e) - e
        delays[i] = np.median(d)
        scores[i] = np.mean(np.abs(d - delays[i]))
    if not np.isfinite(scores).any():
        return None
    b = int(np.argmin(scores))
    total = offs + delays
    far = np.abs(total - total[b]) >= 0.4 * rr
    alt = float(scores[far].min()) if far.any() and np.isfinite(scores[far]).any() else np.inf
    eps = 1e-4
    return {"offset_s": float(total[b]), "jitter_ms": round(float(scores[b]) * 1e3, 1),
            "ambiguity": round(float((scores[b] + eps) / (alt + eps)), 3) if np.isfinite(alt) else None,
            "beat_period_s": round(rr, 3)}


def beat_residuals(events_t, peaks_t, offset_s: float):
    """Signed gap (s) from each shifted event to its nearest peak; NaN outside the peak span."""
    ev, pk = np.asarray(events_t, float) + offset_s, np.asarray(peaks_t, float)
    out = np.full(ev.size, np.nan)
    if len(pk) < 2:
        return out
    ok = (ev >= pk[0]) & (ev <= pk[-1])
    out[ok] = (_nearest(pk, ev) - ev)[ok]
    return out


def interval_correlation(events_t, peaks_t, offset_s: float, tol_s: float = 0.12, max_rr_s: float = 1.5):
    """Correlation of beat-to-beat intervals between events and their matched peaks: (r, n).

    The heart speeds up on each in-breath and slows on each out-breath (respiratory sinus
    arrhythmia). That pattern only lines up at the true offset, so this separates offsets
    one beat apart even when the rate is steady.
    """
    ev, pk = np.asarray(events_t, float) + offset_s, np.asarray(peaks_t, float)
    if len(ev) < 5 or len(pk) < 5:
        return None, 0
    near = _nearest(pk, ev)
    m = np.abs(near - ev) < tol_s
    e, p = ev[m], near[m]
    de, dp = np.diff(e), np.diff(p)
    pos = (de > 0) & (de < max_rr_s)
    if pos.sum() < 10:
        return None, int(pos.sum())
    lim = 1.4 * np.median(de[pos])  # an interval spanning a skipped beat is ~2x long
    ok = pos & (de < lim) & (dp > 0) & (dp < lim)
    if ok.sum() < 10 or np.std(de[ok]) == 0 or np.std(dp[ok]) == 0:
        return None, int(ok.sum())
    return float(np.corrcoef(de[ok], dp[ok])[0, 1]), int(ok.sum())


def lock_alignment(events_t, peaks_t, win_s: float = 20.0, step_s: float = 5.0, search_s: float = 2.0,
                   tol_s: float = 0.08):
    """Find the window where `events_t` lock onto `peaks_t` most clearly, then test it everywhere.

    Confidence is "high" when the best window is unambiguous (< 0.35, >= 10 beats), >= 85 %
    of beats land within tol_s of a peak, and the interval pattern correlates best at this
    offset rather than one beat either side (r > 0.5).
    """
    ev, pk = np.asarray(events_t, float), np.asarray(peaks_t, float)
    if len(ev) < 5 or len(pk) < 5:
        return None
    windows = []
    for s in np.arange(ev[0], max(ev[0] + 1e-9, ev[-1] - win_s + step_s), step_s):
        sel = ev[(ev >= s) & (ev < s + win_s)]
        fit = refine_offset(sel, pk, search_s=search_s) if len(sel) >= 10 else None
        if fit and fit["ambiguity"] is not None:
            windows.append({"start_t_s": round(float(s), 2), "n_beats": int(len(sel)), **fit})
    if not windows:
        return None
    best = min(windows, key=lambda w: (w["ambiguity"], w["jitter_ms"]))
    off, rr = best["offset_s"], best["beat_period_s"]
    res = beat_residuals(ev, pk, off)
    ok = np.isfinite(res)
    res_c = res[ok] - np.median(res[ok]) if ok.any() else np.array([])
    frac = float(np.mean(np.abs(res_c) <= tol_s)) if len(res_c) else 0.0
    shifts = {k: interval_correlation(ev, pk, off + k * rr)[0] for k in (-2, -1, 0, 1, 2)}
    r0 = shifts[0]
    others = [v for k, v in shifts.items() if k != 0 and v is not None]
    rr_ok = r0 is not None and r0 > 0.5 and all(r0 > v for v in others)
    high = best["ambiguity"] < 0.35 and best["n_beats"] >= 10 and frac >= 0.85 and rr_ok
    return {"offset_s": off, "confidence": "high" if high else "low", "best_window": best,
            "frac_within_tol": round(frac, 3), "residual_sd_ms": round(float(np.std(res_c)) * 1e3, 1) if len(res_c) else None,
            "interval_corr_by_beat_shift": {str(k): (round(v, 3) if v is not None else None) for k, v in shifts.items()}}


def xcorr_lag(x, y, fs: float, max_lag_s: float):
    """The lag (s) that best lines y up with x, and the normalised correlation there.

    If y(t) = x(t - D), returns (+D, r). Only |lag| <= max_lag_s is searched; the peak is
    refined between samples with a parabola.
    """
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    L = int(round(max_lag_s * fs))
    lags = np.arange(-L, L + 1)
    r = np.empty(lags.size)
    for i, k in enumerate(lags):
        a, b = (x[:n - k], y[k:]) if k >= 0 else (x[-k:], y[:n + k])
        d = np.sqrt((a * a).sum() * (b * b).sum())
        r[i] = (a * b).sum() / d if d else 0.0
    i = int(np.argmax(r))
    frac = 0.0
    if 0 < i < len(r) - 1:
        den = r[i - 1] - 2 * r[i] + r[i + 1]
        if den < 0:
            frac = 0.5 * (r[i - 1] - r[i + 1]) / den
    return float((lags[i] + frac) / fs), float(r[i])
