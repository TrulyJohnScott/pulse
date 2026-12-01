"""How soon can Pulse trust a fingertip pulse, and what does trusting earlier cost?

    uv run --group notebook python notebooks/early_trust.py

Variants of the live algorithm (pulseCore.ts options), each scored on
  time to the first rate shown (a provisional "≈" rate counts), and whether that rate was right (within 10 %);
  how often a shown rate is wrong afterwards;
  false alarms: how often any rate appears on a signal with no pulse in it.
Signals: simulated fingertips (50-120 bpm, clean and weak), pure noise with drift and finger shifts (no pulse),
and the real 40 s fingertip clip restarted at 5 points (Apple Watch as the reference).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rerun_clip import PLAY, frame_values, run_core  # noqa: E402
import slow_hr_sim as S  # noqa: E402

VARIANTS = {
    "now": {},
    "hold 0.5 s": {"holdS": 0.5, "adaptiveFingerGap": True},
    "hold 0.5 s + 2 intervals": {"holdS": 0.5, "minIntervals": 2, "adaptiveFingerGap": True},
    "+ early ≈ rate (ac ≥ 0.7, 2.5 s)": {"holdS": 0.5, "minIntervals": 2, "adaptiveFingerGap": True, "earlyAcf": True, "earlyAcfMin": 0.7, "earlyAcfS": 2.5},
    "+ early ≈ rate (ac ≥ 0.8, 2 s)": {"holdS": 0.5, "minIntervals": 2, "adaptiveFingerGap": True, "earlyAcf": True, "earlyAcfMin": 0.8, "earlyAcfS": 2.0},
}


def shown_rate(s):
    return s["bpm"] if s["bpm"] else s.get("provisionalBpm")


def first_rate(snaps, truth_bpm_at):
    """(time of the first displayed rate, was it within 10 %, share of displayed frames that are wrong)."""
    first, ok_first, wrong, total = None, None, 0, 0
    for s in snaps:
        r = shown_rate(s)
        if not r:
            continue
        tb = truth_bpm_at(s["t"])
        if tb is None:
            continue
        bad = abs(r - tb) > 0.1 * tb
        total += 1
        wrong += bad
        if first is None:
            first, ok_first = s["t"], not bad
    return first, ok_first, (wrong / total if total else None)


def noise_signal(seed, dur=40.0, fs=30.0, shifts=True):
    rng = np.random.default_rng(seed)
    tf = np.sort(np.arange(0, dur, 1 / fs) + rng.normal(0, 0.006, int(dur * fs)))
    g = 10.0 * (1 + 0.02 * np.sin(2 * np.pi * 0.05 * tf + rng.uniform(0, 6)) + 0.005 * np.sin(2 * np.pi * 0.2 * tf))
    g = g + rng.normal(0, 0.012, len(tf))
    if shifts:
        for c in rng.uniform(2, 38, 3):
            g = g * (1 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.1) / (1 + np.exp(-(tf - c) / 0.2)))
    return tf, g


def main():
    results = {}
    meta = json.loads((PLAY / "clips" / "good-finger.json").read_text())
    rgb_c, chan_c, _, _ = frame_values(PLAY / meta["file"], [0.3, 0.3, 0.4, 0.4], "g", "mean")
    t_c = np.arange(len(chan_c)) / meta["fps"]
    wb = np.array(meta["truth"]["t"])
    ibi = np.diff(wb); mid = (wb[1:] + wb[:-1]) / 2
    keep = (ibi > 0.4) & (ibi < 1.2)

    def watch_bpm(t_abs):
        m = (mid > t_abs - 3) & (mid < t_abs + 1) & keep[: len(mid)]
        return 60 / np.median(ibi[m]) if m.any() else None

    for name, opts in VARIANTS.items():
        row = {"sim_first": [], "sim_first_ok": [], "sim_wrong": [], "noise_shown": [], "real_first": [], "real_first_ok": [], "real_wrong": []}
        for bpm in (50, 65, 80, 100, 120):
            for pulse_pct, noise_pct in ((1.0, 0.1), (0.6, 0.12)):
                for seed in (0, 1):
                    tf, g, _ = S.synth(bpm, 0.3, dur=25, seed=seed, pulse_pct=pulse_pct, noise_pct=noise_pct)
                    rgb = np.column_stack([np.full_like(g, 60.0), g, np.full_like(g, 10.0)])
                    snaps = run_core(tf, rgb, g, "finger", opts)
                    f, ok, wr = first_rate(snaps, lambda t, b=bpm: b)
                    row["sim_first"].append(f if f is not None else np.nan); row["sim_first_ok"].append(ok); row["sim_wrong"].append(wr)
        for seed in range(6):
            tf, g = noise_signal(seed)
            rgb = np.column_stack([np.full_like(g, 60.0), g, np.full_like(g, 10.0)])
            snaps = run_core(tf, rgb, g, "finger", opts)
            row["noise_shown"].append(np.mean([bool(shown_rate(s)) for s in snaps]))
        for start in (0, 6, 12, 18, 24):
            m = t_c >= start
            tt = t_c[m] - start
            snaps = run_core(tt, rgb_c[m], chan_c[m], "finger", opts)
            f, ok, wr = first_rate(snaps, lambda t, s0=start: watch_bpm(t + s0))
            row["real_first"].append(f if f is not None else np.nan); row["real_first_ok"].append(ok); row["real_wrong"].append(wr)
        results[name] = row

    def pct(xs):
        xs = [x for x in xs if x is not None]
        return f"{np.mean(xs):.0%}" if xs else "-"

    def med(xs):
        xs = [x for x in xs if np.isfinite(x)]
        return f"{np.median(xs):.1f} s" if xs else "never"

    print(f"{'variant':36s} | {'simulated: first rate':>22s} {'right':>6s} {'wrong later':>11s} | {'real clip: first':>16s} {'right':>6s} {'wrong later':>11s} | {'no pulse: rate shown':>20s}")
    for name, r in results.items():
        never = sum(1 for x in r["sim_first"] if not np.isfinite(x))
        print(f"{name:36s} | {med(r['sim_first']):>14s} ({never:2d} never) {pct(r['sim_first_ok']):>6s} {pct(r['sim_wrong']):>11s} | "
              f"{med(r['real_first']):>16s} {pct(r['real_first_ok']):>6s} {pct(r['real_wrong']):>11s} | {np.mean(r['noise_shown']):>20.1%}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "early_trust.json").write_text(json.dumps(results, default=lambda o: None if o is None else float(o), indent=1))


if __name__ == "__main__":
    main()
