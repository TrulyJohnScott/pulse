"""Can the Pulse live algorithm read a slow heart? A synthetic fingertip at 40-120 bpm through pulseCore.ts.

    uv run --group notebook python notebooks/slow_hr_sim.py

The beat shape is fixed in time, as a real pulse is (it does not stretch with the heart rate): a fast upstroke
to the systolic peak at ~0.15 s, the dicrotic notch at ~0.33 s and the dicrotic wave at ~0.42 s, then an
exponential fall through diastole. At a slow rate the gap after the dicrotic wave just gets longer.
Every combination of heart rate and dicrotic-wave size runs through the app's own algorithm (finger mode,
30 fps camera with frame jitter, camera noise, slow drift, breathing). Reports what the app would show.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rerun_clip import run_core  # noqa: E402
from replay import app_beat_rule  # noqa: E402


def beat_shape(dt, dicrotic=0.25):
    """Pulse shape vs time since the beat's foot (s): systolic peak, notch, dicrotic wave, diastolic decay."""
    dt = np.asarray(dt, float)
    up = np.where(dt < 0.15, np.sin(np.clip(dt, 0, 0.15) / 0.15 * np.pi / 2) ** 2, 0.0)
    fall = np.where(dt >= 0.15, np.exp(-(dt - 0.15) / 0.35), 0.0)
    wave = dicrotic * np.exp(-(((dt - 0.42) / 0.06) ** 2))
    notch = -0.6 * dicrotic * np.exp(-(((dt - 0.33) / 0.035) ** 2))
    return np.where(dt >= 0, up + fall + wave + notch, 0.0)


def synth(bpm, dicrotic, dur=40.0, fs=30.0, seed=0, pulse_pct=1.0, noise_pct=0.1):
    """Green level of a fingertip: a dip per beat (blood absorbs), drift, breathing, camera noise, frame jitter."""
    rng = np.random.default_rng(seed)
    beats, t = [], 0.3
    while t < dur + 2:
        beats.append(t)
        t += 60 / bpm * (1 + 0.04 * np.sin(2 * np.pi * 0.2 * t)) + rng.normal(0, 0.01)
    beats = np.array(beats)
    tf = np.arange(0, dur, 1 / fs) + rng.normal(0, 0.006, int(dur * fs))   # frame times with jitter
    tf.sort()
    p = np.zeros_like(tf)
    for b in beats:
        m = (tf >= b) & (tf < b + 2.5)
        p[m] += beat_shape(tf[m] - b, dicrotic)
    level = 10.0 * (1 + 0.02 * np.sin(2 * np.pi * 0.05 * tf) + 0.005 * np.sin(2 * np.pi * 0.2 * tf))
    g = level * (1 - pulse_pct / 100 * p) + rng.normal(0, noise_pct / 100 * 10, len(tf))
    # the beat time the app should report is the systolic peak (~0.15 s after the foot)
    return tf, g, beats + 0.15


def run(bpm, dicrotic, seed=0):
    tf, g, truth = synth(bpm, dicrotic, seed=seed)
    rgb = np.column_stack([np.full_like(g, 60.0), g, np.full_like(g, 10.0)])
    snaps = run_core(tf, rgb, g, "finger")
    late = [s for s in snaps if s["t"] > 10]                    # after a warm-up
    shown = np.mean([s["shown"] for s in late])
    rates = [s["bpm"] for s in late if s["bpm"]]
    beats = app_beat_rule([b for s in snaps for b in s["newBeats"]])
    beats = beats[beats > 10]
    tr = truth[(truth > 10) & (truth < tf[-1] - 0.2)]
    extra = len(beats) - len(tr)
    fails = {}
    for s in late:
        for k, v in s["checks"].items():
            if not v:
                fails[k] = fails.get(k, 0) + 1
    return {"bpm": bpm, "dicrotic": dicrotic, "shown": shown, "rate_median": float(np.median(rates)) if rates else None,
            "beats": len(beats), "true_beats": len(tr), "extra": extra,
            "fails": {k: round(v / len(late), 2) for k, v in fails.items()}}


def main():
    rows = []
    print(f"{'bpm':>4s} {'dicrotic':>8s} {'rate shown':>10s} {'rate given':>10s} {'beats':>9s}  failing checks")
    for bpm in (40, 45, 50, 55, 58, 65, 75, 90, 110):
        for dic in (0.0, 0.15, 0.3, 0.45):
            r = run(bpm, dic)
            rows.append(r)
            rate = "-" if r["rate_median"] is None else f"{r['rate_median']:.0f}"
            print(f"{bpm:4d} {dic:8.2f} {r['shown']:10.0%} {rate:>10s} {r['beats']:4d}/{r['true_beats']:<4d}  {r['fails']}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "slow_hr_sim.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
