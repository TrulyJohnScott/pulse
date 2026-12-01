"""Slow vs normal heart rates under real-world stress (weak pulse, finger shifts, a big dicrotic wave), with and
without the adaptive fingertip gap. uv run --group notebook python notebooks/slow_hr_stress.py"""
import sys, numpy as np
sys.path.insert(0, "notebooks")
import slow_hr_sim as S
from rerun_clip import run_core
from replay import app_beat_rule

def synth_hard(bpm, dic, pulse_pct, noise_pct, shifts_per_min, seed):
    tf, g, truth = S.synth(bpm, dic, seed=seed, pulse_pct=pulse_pct, noise_pct=noise_pct)
    rng = np.random.default_rng(seed + 100)
    n = int(40 / 60 * shifts_per_min)
    for c in rng.uniform(3, 38, n):           # a pressure shift: the level moves ~5-15 % over ~1 s and stays
        amp = rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)
        g = g * (1 + amp / (1 + np.exp(-(tf - c) / 0.2)))
    return tf, g, truth

def run(bpm, dic, pulse_pct, noise_pct, shifts, seeds=(0, 1, 2), opts=None):
    shown, rates, ratio = [], [], []
    for sd in seeds:
        tf, g, truth = synth_hard(bpm, dic, pulse_pct, noise_pct, shifts, sd)
        rgb = np.column_stack([np.full_like(g, 60.0), g, np.full_like(g, 10.0)])
        snaps = run_core(tf, rgb, g, "finger", opts)
        late = [s for s in snaps if s["t"] > 10]
        shown.append(np.mean([s["shown"] for s in late]))
        rates += [s["bpm"] for s in late if s["bpm"]]
        b = app_beat_rule([x for s in snaps for x in s["newBeats"]]); b = b[b > 10]
        tr = truth[(truth > 10) & (truth < tf[-1] - 0.2)]
        ratio.append(len(b) / len(tr))
    r = np.array(rates)
    wrong = np.mean(np.abs(r - bpm) > 0.15 * bpm) if len(r) else float("nan")
    return np.mean(shown), (np.median(r) if len(r) else None), wrong, np.mean(ratio)

print(f"{'condition':44s} | {'50 bpm':^26s} | {'58 bpm':^26s} | {'75 bpm':^26s}")
print(f"{'':44s} | {'shown  rate  wrong  beats':^26s} | {'shown  rate  wrong  beats':^26s} | {'shown  rate  wrong  beats':^26s}")
conds = [("clean, pulse 1 %, noise 0.1 %", 0.25, 1.0, 0.1, 0),
         ("big dicrotic wave (0.6 of the peak)", 0.6, 1.0, 0.1, 0),
         ("weak pulse 0.4 %, noise 0.15 %", 0.25, 0.4, 0.15, 0),
         ("finger shifts, 5 per minute", 0.25, 1.0, 0.1, 5),
         ("weak pulse + shifts", 0.25, 0.4, 0.15, 5),
         ("weak pulse + shifts + big dicrotic", 0.6, 0.4, 0.15, 5)]
for label, opts in (("NOW (fixed 0.33 s gap)", None), ("FIX (adaptive gap)", {"adaptiveFingerGap": True})):
  print("---", label)
  for name, dic, pp, nn, sh in conds:
    cells = []
    for bpm in (50, 58, 75):
        s, rt, wr, br = run(bpm, dic, pp, nn, sh, opts=opts)
        cells.append(f"{s:5.0%} {('-' if rt is None else f'{rt:4.0f}'):>5s} {wr:5.0%} {br:5.2f}x")
    print(f"{name:44s} | " + " | ".join(f"{c:^26s}" for c in cells))
