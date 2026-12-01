"""Beat detectors side by side, scored against the Apple Watch beats.

    uv run python experiments/beat_benchmark.py <triad.json>

The triad file (pulse_harmony.triad format) holds each camera's colour means on the shared clock and the
watch beats. Every detector sees the same pulse signal; each is scored with match_beats against the
watch: sensitivity, precision, F1, the constant delay, the jitter around it, and beat-to-beat interval
agreement. Peak detectors and onset (foot) detectors have different delays; match_beats estimates each
one's own delay, so what is compared is how consistently each one times the beats.

Detectors
  baseline     band-pass 0.7-3.5 Hz, scipy find_peaks (spacing 1/3.5 s, prominence 0.3 SD): pulse_harmony
  msptd-peak   MSPTD peaks (Bishop & Ercole 2018; PPG-beats port, MIT) on 0.5-8 Hz
  msptd-onset  MSPTD troughs (pulse feet)
  qppg-30      qppg onsets (Zong / Li; PhysioNet toolbox port, GPL) on 0.5-8 Hz at 30 Hz
  qppg-125     the same, resampled to 125 Hz first, the rate it was designed for
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # pulse_harmony/ at the repo root
import pulse_harmony as ph  # noqa: E402
from pulse_harmony import msptd as M  # noqa: E402
try:  # qppg is GPL (PhysioNet toolbox port) and lives outside this MIT repo; its rows are skipped without it
    from qppg import qppg  # noqa: E402
except ImportError:
    qppg = None


def detectors(t, raw, fs):
    nar = ph.bandpass(raw, fs, 0.7, 3.5)
    wide = ph.bandpass(raw, fs, 0.5, 8.0)
    out = {"baseline": ph.detect_beats(t, nar, fs)}
    pk, on = M.msptd(wide, fs)
    out["msptd-peak"] = t[pk]
    out["msptd-onset"] = t[on]
    if qppg is not None:
        out["qppg-30"] = t[qppg(wide, fs)]
    up = 125.0 / fs
    w125 = resample_poly(wide, 25, 6) if abs(fs - 30) < 1e-6 else np.interp(np.arange(0, len(wide), 1 / up), np.arange(len(wide)), wide)
    if qppg is not None:
        out["qppg-125"] = t[0] + qppg(w125, 125.0) / 125.0
    return out


def score(ref, det, t0, t1):
    ref = ref[(ref >= t0) & (ref <= t1)]
    det = det[(det >= t0) & (det <= t1)]
    m = ph.match_beats(ref, det, tol_s=0.15)
    f1 = 2 * m["sensitivity"] * m["precision"] / (m["sensitivity"] + m["precision"]) if m["n_matched"] else 0.0
    ia = ph.interval_agreement(m["pairs"])
    return {"n_det": int(len(det)), "n_ref": int(len(ref)), "sens": m["sensitivity"], "prec": m["precision"], "f1": f1,
            "delay_ms": m["delay_ms"], "jitter_ms": m["jitter_ms"], "ibi_r": ia["r"], "ibi_mae_ms": ia["mae_ms"]}


def main():
    tr = ph.load(sys.argv[1])
    watch = np.asarray(tr["sources"]["watch"]["beats"], float)
    results = {}
    for key, src in tr["sources"].items():
        if src.get("kind") != "camera":
            continue
        fs = float(src["fs"])
        rgb = np.column_stack([src["r"], src["g"], src["b"]])
        t = float(src["t0"]) + np.arange(len(rgb)) / fs
        raw = ph.pulse_signal(rgb, fs, src.get("method", "green"))
        dets = detectors(t, raw, fs)
        spans = {"whole overlap": (max(t[0], watch[0]), min(t[-1], watch[-1])), "clean 60-220 s": (60.0, 220.0)}
        for sname, (a, b) in spans.items():
            print(f"\n== {src['label']} ({src.get('method')}) vs watch, {sname}")
            print(f"{'detector':12s} {'found':>6s} {'real':>6s} {'F1':>6s} {'delay':>8s} {'jitter':>8s} {'IBI r':>6s} {'IBI err':>8s}")
            for name, d in dets.items():
                s = score(watch, np.sort(d), a, b)
                results[f"{key}|{sname}|{name}"] = s
                fmt = lambda v, f: "-" if v is None else format(v, f)
                print(f"{name:12s} {s['sens']:6.1%} {s['prec']:6.1%} {s['f1']:6.3f} {fmt(s['delay_ms'], '7.0f')}ms {fmt(s['jitter_ms'], '7.1f')}ms {fmt(s['ibi_r'], '6.3f')} {fmt(s['ibi_mae_ms'], '7.1f')}ms")
    out = Path(sys.argv[1]).with_suffix(".benchmark.json")
    out.write_text(json.dumps(results, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
