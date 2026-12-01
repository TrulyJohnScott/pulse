"""How well do different sensors agree about the same heart?

Three ways to see the same heartbeat:

  Apple Watch      green LEDs under the wrist: beat times from its optical sensor
  Fingertip        a fingertip pressed on a laptop webcam: light through the finger
  Face             an iPhone filming the forehead: tiny colour changes in the skin

Every beat leaves the heart once, so every sensor should see it, each a little later the
farther its site is from the heart (pulse transit time). Agreement is measured at three
levels, from coarse to fine:

  rate      windowed heart rate per sensor: mean absolute difference, bias, limits of agreement
  beats     one-to-one beat matching: how many beats both saw, the constant delay between
            them, and the jitter around that delay
  rhythm    beat-to-beat intervals: does each sensor see the same speeding up and slowing
            down? (correlation of the interval series)
"""

from __future__ import annotations

import itertools

import numpy as np

from .beats import windowed_beat_hr, windowed_hr


def match_beats(ref, other, tol_s: float = 0.15, max_delay_s: float = 0.4) -> dict:
    """Pair each beat in `ref` with at most one beat in `other`.

    First estimates the constant delay of `other` behind `ref` (median of nearest gaps
    within max_delay_s), then matches greedily within tol_s of that delay.

    Returns pairs (ref_t, other_t), sensitivity (share of ref beats found), precision
    (share of other beats that are real), delay_ms (median), jitter_ms (SD around it).
    """
    a, b = np.sort(np.asarray(ref, float)), np.sort(np.asarray(other, float))
    empty = {"pairs": np.zeros((0, 2)), "n_ref": len(a), "n_other": len(b), "n_matched": 0,
             "sensitivity": 0.0, "precision": 0.0, "delay_ms": None, "jitter_ms": None}
    if len(a) == 0 or len(b) == 0:
        return empty
    # overlap only: beats outside the other sensor's span can't be matched
    lo, hi = max(a[0], b[0]) - tol_s, min(a[-1], b[-1]) + tol_s
    a, b = a[(a >= lo) & (a <= hi)], b[(b >= lo) & (b <= hi)]
    if len(a) == 0 or len(b) == 0:
        return empty
    j = np.clip(np.searchsorted(b, a), 1, max(1, len(b) - 1))
    cand = np.where(np.abs(b[j] - a) < np.abs(b[j - 1] - a), b[j], b[j - 1]) if len(b) > 1 else np.full(len(a), b[0])
    gaps = cand - a
    close = np.abs(gaps) <= max_delay_s
    delay = float(np.median(gaps[close])) if close.any() else 0.0

    pairs, used, k = [], np.zeros(len(b), bool), 0
    for t in a:
        target = t + delay
        while k < len(b) - 1 and b[k + 1] <= target:
            k += 1
        best = None
        for i in (k - 1, k, k + 1):
            if 0 <= i < len(b) and not used[i] and abs(b[i] - target) <= tol_s:
                if best is None or abs(b[i] - target) < abs(b[best] - target):
                    best = i
        if best is not None:
            used[best] = True
            pairs.append((t, b[best]))
    pairs = np.array(pairs).reshape(-1, 2)
    d = pairs[:, 1] - pairs[:, 0] if len(pairs) else np.array([])
    return {"pairs": pairs, "n_ref": len(a), "n_other": len(b), "n_matched": len(pairs),
            "sensitivity": len(pairs) / len(a), "precision": len(pairs) / len(b),
            "delay_ms": float(np.median(d) * 1e3) if len(d) else None,
            "jitter_ms": float(np.std(d - np.median(d)) * 1e3) if len(d) > 1 else None}


def interval_agreement(pairs, max_ibi_s: float = 1.5) -> dict:
    """From matched beat pairs: do both sensors see the same beat-to-beat intervals?

    Only intervals between consecutive matched beats on both sides count (a missed beat
    would make a double-length interval). Returns r (correlation), mae_ms, n.
    """
    p = np.asarray(pairs, float)
    if len(p) < 4:
        return {"r": None, "mae_ms": None, "n": 0}
    da, db = np.diff(p[:, 0]), np.diff(p[:, 1])
    med = np.median(da)
    ok = (da > 0) & (da < min(max_ibi_s, 1.4 * med)) & (db > 0) & (db < min(max_ibi_s, 1.4 * med))
    da, db = da[ok], db[ok]
    if len(da) < 3:
        return {"r": None, "mae_ms": None, "n": int(len(da))}
    r = float(np.corrcoef(da, db)[0, 1]) if np.std(da) > 0 and np.std(db) > 0 else None
    return {"r": r, "mae_ms": float(np.mean(np.abs(da - db)) * 1e3), "n": int(len(da))}


def rate_agreement(bpm_a, bpm_b) -> dict:
    """Bland-Altman on paired heart-rate estimates: mae, bias (b - a), 95 % limits."""
    a, b = np.asarray(bpm_a, float), np.asarray(bpm_b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = b[ok] - a[ok]
    if len(d) == 0:
        return {"n": 0, "mae": None, "bias": None, "loa": None}
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    bias = float(np.mean(d))
    return {"n": int(len(d)), "mae": float(np.mean(np.abs(d))), "bias": bias,
            "loa": [bias - 1.96 * sd, bias + 1.96 * sd]}


def source_rates(src: dict, t0: float, t1: float, win_s: float = 12.0, step_s: float = 6.0):
    """Windowed heart rate for one source dict (see triad.py) on the shared windows."""
    if src.get("pulse") is not None:
        t, x, fs = np.asarray(src["t"]), np.asarray(src["pulse"]), src["fs"]
        c, b = windowed_hr(t, x, fs, win_s, step_s)
        grid = np.arange(t0, t1 - win_s + 1e-9, step_s) + win_s / 2
        return grid, np.interp(grid, c, b, left=np.nan, right=np.nan) if len(c) else np.full(len(grid), np.nan)
    return windowed_beat_hr(src["beats"], t0, t1, win_s, step_s)


def harmony(sources: dict, reference: str | None = None, tol_bpm: float = 3.0,
            win_s: float = 12.0, step_s: float = 6.0, beat_tol_s: float = 0.15) -> dict:
    """Agreement across every pair of sources.

    `sources`: {name: {"beats": [...], optionally "t", "pulse", "fs"}} all on one clock.
    `reference` (default: the first) is the one others are scored against.
    Returns per-pair beat/rhythm/rate agreement, the shared rate windows, and `in_tune`:
    the share of windows where every source is within tol_bpm of the reference.
    """
    names = list(sources)
    ref = reference or names[0]
    t0 = min(float(np.min(s["beats"])) for s in sources.values() if len(s["beats"]))
    t1 = max(float(np.max(s["beats"])) for s in sources.values() if len(s["beats"]))
    rates = {}
    centres = None
    for n, s in sources.items():
        centres, rates[n] = source_rates(s, t0, t1, win_s, step_s)
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        if b == ref:
            a, b = b, a
        m = match_beats(sources[a]["beats"], sources[b]["beats"], tol_s=beat_tol_s)
        pairs[f"{a}~{b}"] = {
            "a": a, "b": b,
            "beats": {k: v for k, v in m.items() if k != "pairs"},
            "rhythm": interval_agreement(m["pairs"]),
            "rate": rate_agreement(rates[a], rates[b]),
        }
    stack = np.array([rates[n] for n in names])
    ok = np.all(np.isfinite(stack), axis=0)
    dev = np.abs(stack - stack[names.index(ref)])
    tune = np.all(dev <= tol_bpm, axis=0) & ok
    return {"reference": ref, "window_s": win_s, "step_s": step_s,
            "centres": centres, "rates": rates, "pairs": pairs,
            "in_tune": float(tune[ok].mean()) if ok.any() else None, "in_tune_mask": tune}
