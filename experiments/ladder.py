"""Ladder of sophistication: each processing step added, and how much it buys, scored
against the Apple Watch beats (an independent sensor on the same heartbeats).

    uv run python ladder.py sessions/<session>

Finger beat detection, one step per rung:
  1 raw peaks        local maxima of the flipped raw red level, at least 0.29 s apart
  2 band-pass        0.7-3.5 Hz zero-phase filter first; peaks must stand out by 0.3x the
                     whole-recording spread (the original pipeline)
  3 sub-frame        parabola through each peak: beat time between video frames
  4 local threshold  "stand out" judged against the last few seconds, not the whole recording,
                     so beats survive when contact weakens
  5 HR-aware spacing estimate the heart rate from the spectrum and refuse two beats closer
                     than 0.6 of a beat interval (removes the dicrotic second bump)
  6 interval check   drop beats whose interval disagrees with its neighbours (missed / extra
                     beats), as an HRV pipeline would
  7 upstroke timing  time each beat at the steepest rise instead of the rounded top

Scores (watch span only):
  Before matching, the slow finger-to-watch offset (drifts ~100 ms over the run) is removed
  with a 30 s running median, so the scores measure detection, not alignment.
  found          share of watch beats with a finger beat within 80 ms (sensitivity)
  real           share of finger beats with a watch beat within 80 ms (precision)
  interval err   SD of finger-minus-watch beat intervals on matched consecutive beats (ms)
  HR err         mean |finger HR - watch HR| over 10 s windows (bpm)
  RMSSD err      |finger RMSSD - watch RMSSD| over the same span (ms)

Writes <session>/ladder/ladder.json and ladder_finger.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

import common as ap
import vitals as v

FS = 30.0
MIN_GAP = int(FS / ap.HR_BAND[1])  # 0.29 s: 210 bpm


def rung_raw(t, red, pulse):
    pk, _ = find_peaks(-red, distance=MIN_GAP)
    return t[pk]


def rung_bandpass(t, red, pulse):
    pk, _ = find_peaks(pulse, distance=MIN_GAP, prominence=0.3 * np.std(pulse))
    return t[pk]


def rung_subframe(t, red, pulse):
    pk, _ = find_peaks(pulse, distance=MIN_GAP, prominence=0.3 * np.std(pulse))
    return ap.subsample_peaks(t, pulse, pk)


def local_peaks(t, pulse, win_s=5.0, k=0.3):
    pk, prop = find_peaks(pulse, distance=MIN_GAP, prominence=0)
    spread = np.sqrt(uniform_filter1d(pulse ** 2, int(win_s * FS), mode="nearest"))
    keep = prop["prominences"] >= k * spread[pk]
    return ap.subsample_peaks(t, pulse, pk[keep])


def rung_local(t, red, pulse):
    return local_peaks(t, pulse)


def local_rate(t, pulse, win_s=8.0, hop_s=1.0):
    """Heart rate (Hz) along the recording from the spectral peak of 8 s windows."""
    n, h = int(win_s * FS), int(hop_s * FS)
    tc, fc = [], []
    f = np.fft.rfftfreq(4096, 1 / FS)
    band = (f >= ap.HR_BAND[0]) & (f <= ap.HR_BAND[1])
    for i in range(0, len(pulse) - n, h):
        seg = pulse[i:i + n] * np.hanning(n)
        p = np.abs(np.fft.rfft(seg, 4096)) ** 2
        tc.append(t[i + n // 2])
        fc.append(f[band][np.argmax(p[band])])
    fc = np.array(fc)
    fc = np.array([np.median(fc[max(0, k - 2):k + 3]) for k in range(len(fc))])  # despike
    return np.interp(t, tc, fc)


def spaced_peaks(t, pulse, frac=0.6):
    """Local-threshold peaks, then keep the most prominent and drop any candidate closer than
    frac x the local beat interval to a kept one (removes the dicrotic second bump)."""
    pk, prop = find_peaks(pulse, distance=MIN_GAP, prominence=0)
    spread = np.sqrt(uniform_filter1d(pulse ** 2, int(5 * FS), mode="nearest"))
    keep = prop["prominences"] >= 0.3 * spread[pk]
    pk, prom = pk[keep], prop["prominences"][keep]
    gap = frac / local_rate(t, pulse)[pk]
    kept = []
    for k in np.argsort(-prom):
        if all(abs(t[pk[k]] - t[pk[q]]) >= gap[k] for q in kept[-50:] if abs(pk[k] - pk[q]) < 3 * FS):
            kept.append(k)
    return ap.subsample_peaks(t, pulse, np.sort(pk[kept]))


def rung_spaced(t, red, pulse):
    return spaced_peaks(t, pulse)


def rung_interval(t, red, pulse):
    b = spaced_peaks(t, pulse)
    tt, ibi, ok = v.clean_ibis(b)
    # keep a beat when the interval ending at it is plausible, plus the first beat of each good run
    keep = np.zeros(len(b), bool)
    keep[1:][ok] = True
    keep[:-1][ok] = True
    return b[keep]


def upstroke(t, pulse, peaks_t, look=0.25):
    """Move each beat to the steepest point of its upstroke (max first derivative in the
    `look` s before the peak), timed between frames with a parabola on the derivative.
    The upstroke is sharper than the rounded top, so its timing jitters less."""
    dx = np.gradient(pulse, t)
    out = []
    for p in peaks_t:
        m = np.flatnonzero((t > p - look) & (t <= p))
        if len(m) < 3:
            out.append(p)
            continue
        k = m[np.argmax(dx[m])]
        out.append(ap.subsample_peaks(t, dx, [k])[0] if 0 < k < len(t) - 1 else t[k])
    return np.array(out)


def rung_upstroke(t, red, pulse):
    return upstroke(t, pulse, rung_interval(t, red, pulse))


RUNGS = [("1 raw peaks", rung_raw), ("2 band-pass", rung_bandpass), ("3 sub-frame timing", rung_subframe),
         ("4 local threshold", rung_local), ("5 HR-aware spacing", rung_spaced),
         ("6 interval check", rung_interval), ("7 upstroke timing", rung_upstroke)]


def hr_windows(beats, lo, hi, win=10.0):
    out = []
    for s in np.arange(lo, hi - win, win / 2):
        b = beats[(beats >= s) & (beats < s + win)]
        ibi = np.diff(b)
        ibi = ibi[(ibi > 0.35) & (ibi < 1.6)]
        out.append(60 / np.median(ibi) if len(ibi) >= 3 else np.nan)
    return np.array(out)


def drift_corrected(b, w, win_s=30.0, max_gap=0.25):
    """Remove the slow finger-to-watch time offset (it drifts by ~100 ms over the recording:
    pulse arrival at the finger vs the wrist, contact pressure, clock residue) so that beats
    are matched on detection, not on alignment. Uses a 30 s running median of the signed gap."""
    if len(b) == 0:
        return b
    j = np.clip(np.searchsorted(w, b), 1, len(w) - 1)
    near = np.where(np.abs(w[j] - b) < np.abs(w[j - 1] - b), w[j], w[j - 1])
    gap = b - near
    ok = np.abs(gap) < max_gap
    off = np.array([np.median(gap[ok & (np.abs(b - x) < win_s / 2)]) if (ok & (np.abs(b - x) < win_s / 2)).sum() >= 5
                    else 0.0 for x in b])
    return b - off


def score(beats, watch, lo, hi):
    w = watch[(watch >= lo) & (watch <= hi)]
    b = drift_corrected(beats[(beats >= lo) & (beats <= hi)], w)
    i, j = v.match_beats(w, b)
    found, real = len(i) / len(w), len(np.unique(j)) / max(len(b), 1)
    c = np.flatnonzero((np.diff(i) == 1) & (np.diff(j) == 1))
    d = ((b[j[c + 1]] - b[j[c]]) - (w[i[c + 1]] - w[i[c]])) * 1000
    hf, hw = hr_windows(b, lo, hi), hr_windows(w, lo, hi)
    ok = np.isfinite(hf) & np.isfinite(hw)
    _, fi, fo = v.clean_ibis(b)
    _, wi, wo = v.clean_ibis(w)
    return {"n_beats": int(len(b)), "found_pct": round(100 * found, 1), "real_pct": round(100 * real, 1),
            "interval_err_ms": round(float(np.std(d)), 1) if len(d) > 5 else None,
            "hr_err_bpm": round(float(np.mean(np.abs(hf[ok] - hw[ok]))), 2),
            "hr_windows_scored_pct": round(100 * ok.sum() / max(np.isfinite(hw).sum(), 1), 1),
            "rmssd_ms": v.hrv(fi, fo)["rmssd_ms"] if fo.sum() > 30 else None, "watch_rmssd_ms": v.hrv(wi, wo)["rmssd_ms"]}


def run(session: Path):
    g = session / "golden"
    p = np.genfromtxt(g / "iphone_finger_ppg.csv", delimiter=",", names=True)
    t, red, pulse = p["t_s"], p["red_raw"], p["pulse_bp"]
    watch = np.genfromtxt(g / "watch_beats.csv", delimiter=",", names=True)["t_s"]
    lo, hi = watch[0], watch[-1]
    weak = (240.0, 290.0)
    out = {"span_s": [round(lo, 1), round(hi, 1)], "weak_span_s": list(weak), "finger": []}
    beats = {}
    for name, fn in RUNGS:
        b = fn(t, red, pulse)
        beats[name] = b
        s = score(b, watch, lo, hi)
        s["weak_stretch"] = {k: s2 for k, s2 in score(b, watch, *weak).items() if k in ("found_pct", "real_pct")}
        out["finger"].append({"rung": name, **s})
    return out, beats, (t, red, pulse, watch)


BREATH_TRUTH = 7.0  # breaths/min: the Apple Watch Breathe pacing; three independent surrogates agree


def breathing_ladder(session: Path) -> list[dict]:
    """60 s windows (hop 10 s) of breathing rate from vitals.json vs the Breathe pace."""
    rows = json.loads((session / "vitals" / "vitals.json").read_text())["breathing_windows"]["rows"]
    keys = ["finger RIAV (pulse amplitude)", "finger RIFV (beat intervals)", "finger RIIV (baseline level)"]
    get = lambda k: np.array([r[k] if r[k] is not None else np.nan for r in rows], float)
    fused = np.nanmedian(np.column_stack([get(k) for k in keys]), 1)
    rungs = [("1 phone microphone", np.array([14.1])),  # MORNING_SUMMARY: counted inhales + exhales
             ("2 webcam head height", get("webcam head height (face box)")),
             ("3 finger pulse amplitude", get(keys[0])),
             ("4 finger beat intervals", get(keys[1])),
             ("5 median of 3 finger signals", fused)]
    out = []
    for name, x in rungs:
        e = np.abs(x[np.isfinite(x)] - BREATH_TRUTH)
        out.append({"rung": name, "n_windows": int(len(e)), "mae_per_min": round(float(e.mean()), 2),
                    "within_1_pct": round(float(np.mean(e <= 1) * 100), 0)})
    return out


def face_ladder(session: Path) -> list[dict]:
    """4 s segments, % within 5 bpm of the finger/watch rate (face_lab method_scores.csv)."""
    import csv
    sc = {(r["source"], r["method"]): r for r in csv.DictReader(open(session / "lab" / "method_scores.csv"))}
    pick = [("1 forehead box, green, FFT", "roi_green", "fft"),
            ("2 + colour combination (POS)", "roi_pos", "fft"),
            ("3 + subspace method (SSA)", "roi_pos", "ssa"),
            ("4 whole frame, Gaussian process", "full_green", "gp"),
            ("finger, same methods (reference)", "finger", "harmonic")]
    return [{"rung": n, "within5_pct": float(sc[(s, m)]["within5_pct"]), "mae_bpm": float(sc[(s, m)]["mae"])}
            for n, s, m in pick if (s, m) in sc]


def plot_side(breath, face, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    a = ax[0]
    vals = [r["mae_per_min"] for r in breath]
    cols = ["#d9c7b0", "#c4a888", "#ad8a62", "#8f6b40", "#6b4d26"]
    a.barh(range(len(vals))[::-1], vals, color=cols)
    for k, (r, val) in enumerate(zip(breath, vals)):
        a.text(val + 0.1, len(vals) - 1 - k, f"{val:.1f} /min off", va="center", fontsize=10)
    a.set_yticks(range(len(vals))[::-1], [r["rung"] for r in breath])
    a.set(xlabel="average error vs the 7/min Breathe pace (breaths per minute)  ↓",
          title="Breathing rate: from the wrong sensor to three signals combined", xlim=(0, max(vals) * 1.3))
    a.spines[["top", "right"]].set_visible(False)
    a = ax[1]
    vals = [r["within5_pct"] for r in face]
    cols = ["#b9cdb9", "#95b595", "#6f9a6f", "#4a7d4a", "#1f5fa8"]
    a.barh(range(len(vals))[::-1], vals, color=cols[:len(vals) - 1] + ["#1f5fa8"])
    for k, val in enumerate(vals):
        a.text(val + 1, len(vals) - 1 - k, f"{val:.0f}%", va="center", fontsize=10)
    a.axvline(10, color="0.4", ls=":")
    a.text(10.5, len(vals) - 0.6, "chance ≈10%", fontsize=9, color="0.3")
    a.set_yticks(range(len(vals))[::-1], [r["rung"] for r in face])
    a.set(xlabel="4 s segments within 5 bpm of the true heart rate (%)  ↑", xlim=(0, 100),
          title="Webcam face: cleverer methods can't lift a pulse below the noise")
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")


def plot(out, beats, data, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, red, pulse, watch = data
    rows = out["finger"]
    names = [r["rung"] for r in rows]
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.45, wspace=0.35)
    metrics = [("found_pct", "watch beats found (%)", True), ("real_pct", "finger beats that are real (%)", True),
               ("interval_err_ms", "beat-interval error (ms)", False), ("hr_err_bpm", "10 s heart-rate error (bpm)", False)]
    cols = ["#ccd5de", "#aebdcc", "#8fa5bb", "#6f8ca9", "#517497", "#335c86", "#173f6b"]
    for k, (key, lab, up) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, k])
        vals = [r[key] if r[key] is not None else np.nan for r in rows]
        ax.bar(range(len(vals)), vals, color=cols)
        for x, val in enumerate(vals):
            ax.text(x, val, f"{val:.0f}" if val >= 10 else f"{val:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(vals)), [n.split()[0] for n in names])
        ax.set_title(lab + ("  ↑" if up else "  ↓"), fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    # example strip: 6 s of weak signal with each rung's beats
    ax = fig.add_subplot(gs[1, :])
    s0, s1 = 247.0, 256.0
    m = (t >= s0) & (t < s1)
    ax.plot(t[m], pulse[m] / np.std(pulse[m]), color="0.35", lw=1.2, label="band-passed finger pulse")
    for x in watch[(watch >= s0) & (watch < s1)]:
        ax.axvline(x, color="#b5413c", lw=1, alpha=0.5)
    for k, (name, b) in enumerate(beats.items()):
        bb = b[(b >= s0) & (b < s1)]
        ax.plot(bb, np.full(len(bb), 3.2 + 0.55 * k), "v", color=cols[k], ms=7)
        ax.text(s1 + 0.05, 3.2 + 0.55 * k, name, va="center", fontsize=9)
    ax.plot([], [], color="#b5413c", alpha=0.5, label="Apple Watch beats")
    ax.set(xlim=(s0, s1), yticks=[], xlabel="session time (s)",
           title="Weak-contact stretch: where each rung puts the beats (markers) vs the watch (red lines).\n"
                 "Rung 7 marks the steepest rise, so it sits ~0.1 s before the top; scoring removes that fixed offset.")
    ax.legend(loc="lower left", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Finger beat detection: each added step (rungs 1-7, named below), scored against the Apple Watch",
                 fontsize=14)
    fig.savefig(path, dpi=110, bbox_inches="tight")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("session", type=Path)
    args = a.parse_args()
    out, beats, data = run(args.session)
    od = args.session / "ladder"
    od.mkdir(exist_ok=True)
    (od / "ladder.json").write_text(json.dumps(out, indent=1))
    plot(out, beats, data, od / "ladder_finger.png")
    out["breathing"] = breathing_ladder(args.session)
    out["face"] = face_ladder(args.session)
    (od / "ladder.json").write_text(json.dumps(out, indent=1))
    plot_side(out["breathing"], out["face"], od / "ladder_breathing_face.png")
    for r in out["breathing"] + out["face"]:
        print(r)
    print(f"{'rung':22} {'beats':>5} {'found%':>7} {'real%':>6} {'ibi ms':>7} {'HR bpm':>7} {'RMSSD':>6}  weak found/real")
    for r in out["finger"]:
        print(f"{r['rung']:22} {r['n_beats']:5d} {r['found_pct']:7.1f} {r['real_pct']:6.1f} {str(r['interval_err_ms']):>7} "
              f"{r['hr_err_bpm']:7.2f} {str(r['rmssd_ms']):>6}  {r['weak_stretch']['found_pct']}/{r['weak_stretch']['real_pct']}")
    print("watch RMSSD", out["finger"][0]["watch_rmssd_ms"])


if __name__ == "__main__":
    main()
