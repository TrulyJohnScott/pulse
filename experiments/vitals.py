"""Ring-style vitals from the finger video: heart rate, HRV and breathing rate, cross-checked.

An Oura ring derives heart rate, HRV and respiratory rate from a finger PPG. This does the
same from the iPhone finger video and checks every number against an independent device:

  beats       finger peaks vs Apple Watch beats: matched beat-to-beat (timing jitter) and
              interval-to-interval (Bland-Altman of IBIs) agreement
  HRV         mean HR, SDNN, RMSSD, pNN50 from each device over the shared clean stretch
  breathing   four surrogates of the same breaths, none of them a breathing sensor:
                RIFV  respiratory sinus arrhythmia: beat intervals shorten on inhale
                RIAV  pulse amplitude modulation (stroke volume changes with breathing)
                RIIV  baseline (DC) modulation of the finger red level (venous return)
                watch RSA from the watch's own beat intervals (independent sensor)
              plus the webcam: the face box's vertical position (head rides on the chest)

    uv run python vitals.py sessions/<session> [--win 60 --hop 10]

Writes <session>/vitals/vitals.json and vitals.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, welch

FS = 4.0  # resampling rate for slow series
RESP = (0.05, 0.6)  # Hz: 3-36 breaths/min


def load_csv(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True)


def clean_ibis(beats: np.ndarray, lo=0.35, hi=1.6, rel=0.25):
    """Intervals between consecutive beats, flagged ok when plausible and within rel of a
    local running median (rejects missed / extra beats)."""
    ibi = np.diff(beats)
    t = beats[1:]
    med = np.array([np.median(ibi[max(0, i - 5): i + 6]) for i in range(len(ibi))])
    ok = (ibi > lo) & (ibi < hi) & (np.abs(ibi - med) < rel * med)
    return t, ibi, ok


def hrv(ibi: np.ndarray, ok: np.ndarray) -> dict:
    x = ibi[ok] * 1000
    # successive differences only between two consecutive good intervals
    pair = ok[1:] & ok[:-1]
    sd = np.diff(ibi * 1000)[pair]
    return {"n_ibi": int(ok.sum()), "mean_hr_bpm": round(60000 / x.mean(), 1),
            "sdnn_ms": round(float(x.std(ddof=1)), 1), "rmssd_ms": round(float(np.sqrt(np.mean(sd ** 2))), 1),
            "pnn50_pct": round(float(np.mean(np.abs(sd) > 50) * 100), 1)}


def match_beats(a: np.ndarray, b: np.ndarray, tol=0.08):
    """Pairs (i, j): b[j] is the nearest beat to a[i] within tol, one-to-one."""
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    j = np.where(np.abs(b[j - 1] - a) < np.abs(b[j] - a), j - 1, j)
    ok = np.abs(b[j] - a) < tol
    return np.flatnonzero(ok), j[ok]


def bandpass(x, lo, hi, fs=FS, order=2):
    b, a = butter(order, [lo, hi], "band", fs=fs)
    return filtfilt(b, a, x)


def series(t, x, grid):
    """Resample an irregular series onto grid (NaN outside)."""
    f = interp1d(t, x, kind="linear", bounds_error=False, fill_value=np.nan)
    return f(grid)


def fill(x):
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def resp_rate(x, fs=FS) -> tuple[float, np.ndarray, np.ndarray]:
    """Breaths/min from the Welch peak in RESP, plus the spectrum (breaths/min, power)."""
    x = x - np.mean(x)
    f, p = welch(x, fs, nperseg=min(len(x), int(64 * fs)), nfft=4096)
    m = (f >= RESP[0]) & (f <= RESP[1])
    return float(f[m][np.argmax(p[m])] * 60), f[m] * 60, p[m] / p[m].max()


def surrogates(session: Path, grid: np.ndarray) -> dict:
    g = session / "golden"
    peaks = np.genfromtxt(g / "iphone_finger_peaks.csv", skip_header=1)
    ppg = load_csv(g / "iphone_finger_ppg.csv")
    tp, red, pulse = ppg["t_s"], ppg["red_raw"], ppg["pulse_bp"]
    out = {}
    t, ibi, ok = clean_ibis(peaks)
    out["finger RIFV (beat intervals)"] = series(t[ok], ibi[ok], grid)
    # pulse amplitude: peak minus preceding trough of the band-passed pulse
    amp_t, amp = [], []
    for a, b in zip(peaks[:-1], peaks[1:]):
        m = (tp > a) & (tp <= b)
        if m.sum() > 5:
            amp_t.append(b)
            amp.append(pulse[m].max() - pulse[m].min())
    amp_t, amp = np.array(amp_t), np.array(amp)
    good = (amp > 0.3 * np.median(amp)) & (amp < 3 * np.median(amp))
    out["finger RIAV (pulse amplitude)"] = series(amp_t[good], amp[good], grid)
    # baseline: mean red over each beat (removes the pulse itself)
    base = np.array([red[(tp > a) & (tp <= b)].mean() if ((tp > a) & (tp <= b)).any() else np.nan
                     for a, b in zip(peaks[:-1], peaks[1:])])
    out["finger RIIV (baseline level)"] = series(peaks[1:], base, grid)
    w = load_csv(g / "watch_beats.csv")["t_s"]
    tw, iw, okw = clean_ibis(w)
    out["watch RSA (its own beats)"] = series(tw[okw], iw[okw], grid)
    f = load_csv(session / "frames.csv")
    yc = (f["roi_y0"] + f["roi_y1"]) / 2
    out["webcam head height (face box)"] = series(f["t_s"], yc, grid)
    return out


def windowed_rates(sig: dict, grid, win, hop):
    starts = np.arange(grid[0], grid[-1] - win, hop)
    rows = []
    for s0 in starts:
        m = (grid >= s0) & (grid < s0 + win)
        row = {"t_mid": float(s0 + win / 2)}
        for k, x in sig.items():
            xs = x[m]
            row[k] = resp_rate(bandpass(fill(xs), *RESP))[0] if np.isfinite(xs).mean() > 0.8 else np.nan
        rows.append(row)
    return rows


def run(session: Path, win: float, hop: float) -> dict:
    g = session / "golden"
    peaks = np.genfromtxt(g / "iphone_finger_peaks.csv", skip_header=1)
    w = load_csv(g / "watch_beats.csv")["t_s"]
    lo, hi = max(peaks[0], w[0]), min(peaks[-1], w[-1])
    res = {"session": session.name, "span_s": [round(lo, 1), round(hi, 1)]}

    # beat-level agreement
    i, j = match_beats(w, peaks)
    gap_ms = (peaks[j] - w[i]) * 1000
    res["beats"] = {"watch_beats": int(len(w)), "matched_within_80ms": int(len(i)),
                    "timing_offset_median_ms": round(float(np.median(gap_ms)), 1),
                    "timing_jitter_iqr_ms": round(float(np.subtract(*np.percentile(gap_ms, [75, 25]))), 1)}
    consec = np.flatnonzero((np.diff(i) == 1) & (np.diff(j) == 1))
    ibi_w = (w[i[consec + 1]] - w[i[consec]]) * 1000
    ibi_f = (peaks[j[consec + 1]] - peaks[j[consec]]) * 1000
    d = ibi_f - ibi_w
    res["ibi_agreement"] = {"n_pairs": int(len(d)), "bias_ms": round(float(d.mean()), 1),
                            "loa_95_ms": [round(float(d.mean() - 1.96 * d.std()), 1),
                                          round(float(d.mean() + 1.96 * d.std()), 1)],
                            "corr": round(float(np.corrcoef(ibi_f, ibi_w)[0, 1]), 3)}

    # HRV over the shared span
    sel = lambda b: b[(b >= lo) & (b <= hi)]
    tf, fi, fo = clean_ibis(sel(peaks))
    tw, wi, wo = clean_ibis(sel(w))
    res["hrv"] = {"finger": hrv(fi, fo), "watch": hrv(wi, wo)}
    # fair comparison: only intervals both devices saw (same beats, each device's own timing).
    # Successive differences only between intervals that are adjacent in time.
    keep = np.abs(ibi_f - ibi_w) < 150  # drop gross mismatches
    idx = consec[keep]
    adj = np.diff(idx) == 1

    def same(x):
        x = x[keep]
        sd = np.diff(x)[adj]
        return {"n_ibi": int(len(x)), "n_successive": int(adj.sum()), "mean_hr_bpm": round(60000 / x.mean(), 1),
                "sdnn_ms": round(float(x.std(ddof=1)), 1), "rmssd_ms": round(float(np.sqrt(np.mean(sd ** 2))), 1),
                "pnn50_pct": round(float(np.mean(np.abs(sd) > 50) * 100), 1)}
    res["hrv_same_beats"] = {"finger": same(ibi_f), "watch": same(ibi_w)}

    # breathing
    grid = np.arange(lo, hi, 1 / FS)
    sig = surrogates(session, grid)
    res["breathing_whole_span_bpm"] = {}
    spectra = {}
    for k, x in sig.items():
        r, fb, p = resp_rate(bandpass(fill(x), *RESP))
        res["breathing_whole_span_bpm"][k] = round(r, 2)
        spectra[k] = (fb, p)
    rows = windowed_rates(sig, grid, win, hop)
    finger = [k for k in sig if k.startswith("finger")]
    agree = [np.nanmax([r[k] for k in finger]) - np.nanmin([r[k] for k in finger]) for r in rows]
    res["breathing_windows"] = {"window_s": win, "hop_s": hop, "n": len(rows),
                                "finger_methods_within_1bpm_pct": round(float(np.mean(np.array(agree) <= 1) * 100), 0),
                                "rows": [{k: (round(v, 2) if np.isfinite(v) else None) for k, v in r.items()} for r in rows]}
    return res, (w, peaks, i, j, ibi_f, ibi_w, tf, fi, fo, tw, wi, wo, spectra, rows, sig, grid)


def plot(res, data, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w, peaks, i, j, ibi_f, ibi_w, tf, fi, fo, tw, wi, wo, spectra, rows, sig, grid = data
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    a = ax[0, 0]
    a.plot(tw[wo], 60 / wi[wo], ".-", ms=3, lw=0.8, label="Apple Watch beats", color="#c0504d")
    a.plot(tf[fo], 60 / fi[fo], ".-", ms=3, lw=0.8, label="iPhone finger video", color="#1f5fa8", alpha=0.8)
    a.set(xlabel="session time (s)", ylabel="beat-to-beat heart rate (bpm)",
          title="Two devices, one heartbeat: instantaneous HR")
    a.legend()
    a = ax[0, 1]
    mean, diff = (ibi_f + ibi_w) / 2, ibi_f - ibi_w
    ia = res["ibi_agreement"]
    a.scatter(mean, diff, s=8, alpha=0.6, color="#1f5fa8")
    a.axhline(ia["bias_ms"], color="k")
    for v in ia["loa_95_ms"]:
        a.axhline(v, color="k", ls="--")
    a.set(xlabel="mean of the two beat intervals (ms)", ylabel="finger − watch (ms)",
          title=f"Bland-Altman, {ia['n_pairs']} matched intervals: bias {ia['bias_ms']} ms, "
                f"95% LoA {ia['loa_95_ms'][0]}…{ia['loa_95_ms'][1]} ms")
    a = ax[1, 0]
    for n, (k, (fb, p)) in enumerate(spectra.items()):
        a.plot(fb, p + n * 1.1, lw=1.4)
        a.text(36.5, n * 1.1 + 0.3, f"{k}\npeak {res['breathing_whole_span_bpm'][k]:.1f}/min", fontsize=8, va="bottom")
    a.set(xlim=(3, 36), xlabel="breaths per minute", yticks=[],
          title="Breathing spectra from signals that are not breathing sensors")
    a = ax[1, 1]
    tm = [r["t_mid"] for r in rows]
    for k in sig:
        a.plot(tm, [r[k] for r in rows], "o-", ms=3, lw=1, label=k)
    a.set(xlabel="session time (s)", ylabel="breaths per minute",
          title=f"Breathing rate, {rows and int(res['breathing_windows']['window_s'])} s windows")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--win", type=float, default=60)
    ap.add_argument("--hop", type=float, default=10)
    a = ap.parse_args()
    res, data = run(a.session, a.win, a.hop)
    od = a.session / "vitals"
    od.mkdir(exist_ok=True)
    (od / "vitals.json").write_text(json.dumps(res, indent=1))
    plot(res, data, od / "vitals.png")
    print(json.dumps({k: v for k, v in res.items() if k != "breathing_windows"}, indent=1))
    print("finger breathing methods within 1/min:", res["breathing_windows"]["finger_methods_within_1bpm_pct"], "%")


if __name__ == "__main__":
    main()
