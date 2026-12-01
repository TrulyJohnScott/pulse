"""A Kalman filter for the heart rate, from beat intervals of one or more sensors.

    uv run --group notebook python notebooks/kalman_hr.py

State: heart rate (bpm) and its rate of change (bpm/s): a random walk in the rate's slope (constant-velocity
model), so a speed-up is part of the model. Each new beat from a sensor gives an interval, and 60 / interval is a
measurement of the rate. A constant phase offset between sensors (finger later than face, clocks a second apart)
cancels in an interval, so sensors with different phases fuse without being aligned to the beat.

Robust to what beat detectors get wrong:
  missed beat   an interval about twice the predicted one: counted as two beats (60 / (interval / 2))
  extra beat    an interval far shorter than predicted: the beat is skipped, so the next interval spans the real gap
  anything else outside 3 standard deviations: rejected
Each sensor's measurement noise adapts to how well its accepted intervals agree with the prediction, so a sensor
going through a bad patch is weighted down automatically.
Shown: the rate is offered while its standard deviation is under SHOW_SD bpm and a beat was accepted recently.

Scored on the BUT PPG chains (good, bad, ramp, slow) against the ECG rate, next to the app's own displayed rate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class RateKF:
    def __init__(self, q=4.0, r0=16.0, show_sd=3.0, stale_s=2.5):
        self.q, self.r0, self.show_sd, self.stale_s = q, r0, show_sd, stale_s
        self.x = None                 # [hr, dhr]
        self.P = None
        self.t = None                 # time of the state
        self.R = {}                   # per-sensor measurement variance (bpm^2)
        self.last = {}                # per-sensor last beat time
        self.pending = {}             # per-sensor first intervals before the filter starts
        self.last_ok = -1e9
        self.rejects = 0              # rejected intervals in a row: 4 means the filter has lost the rhythm
        self.recent = []              # the latest raw intervals (bpm), to re-lock from
        self.ops = 0                  # arithmetic operations, roughly (for the cost comparison)

    def _predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t
        self.ops += 30

    def beat(self, s, tb):
        """A beat from sensor s at time tb."""
        if s not in self.last:
            self.last[s] = tb
            return
        ibi = tb - self.last[s]
        if ibi < 0.25:                # far too short for any heart: an extra beat, skip it
            return
        if ibi > 2.5:                 # a long gap (lost contact): restart this sensor
            self.last[s] = tb
            return
        z = 60.0 / ibi
        self.recent = (self.recent + [z])[-5:]
        if self.x is not None and self.rejects >= 4:          # lost the rhythm: re-lock on the recent intervals
            self.x = np.array([float(np.median(self.recent)), 0.0]); self.P = np.diag([25.0, 4.0]); self.t = tb
            self.rejects = 0; self.last[s] = tb; self.last_ok = tb
            return
        if self.x is None:            # start from the median of the first 3 intervals of any sensor
            pend = self.pending.setdefault(s, [])
            pend.append(z)
            self.last[s] = tb
            if len(pend) >= 3:
                hr0 = float(np.median(pend[-3:]))
                self.x = np.array([hr0, 0.0]); self.P = np.diag([25.0, 4.0]); self.t = tb
                self.last_ok = tb
            return
        self._predict(tb)
        R = self.R.setdefault(s, self.r0)
        S = self.P[0, 0] + R
        v = z - self.x[0]
        if v * v / S > 9.0:
            z2 = 60.0 / (ibi / 2)                               # missed beat: two intervals
            if (z2 - self.x[0]) ** 2 / S <= 9.0:
                z, v = z2, z2 - self.x[0]
            elif z > self.x[0]:                                  # much faster than expected: an extra beat
                self.ops += 10; self.rejects += 1
                return                                           # keep last[s]: the next interval spans the gap
            else:                                                # implausible: reject, move on
                self.last[s] = tb
                self.ops += 10; self.rejects += 1
                return
        K = self.P[:, 0] / S
        self.x = self.x + K * v
        self.P = self.P - np.outer(K, self.P[0, :])
        self.R[s] = float(np.clip(0.95 * R + 0.05 * (v * v), 2.0, 400.0))   # this sensor's noise, learned
        self.last[s] = tb
        self.last_ok = tb
        self.rejects = 0
        self.ops += 40

    def read(self, t):
        """(rate, sd, shown) at time t, without changing the state."""
        if self.x is None:
            return None, None, False
        dt = max(0.0, t - self.t)
        hr = self.x[0] + self.x[1] * dt
        sd = float(np.sqrt(self.P[0, 0] + self.q * dt ** 3 / 3))
        shown = sd < self.show_sd and (t - self.last_ok) < self.stale_s
        return float(hr), sd, shown


def truth_rate(truth, joins, t):
    """ECG rate at each time: median of the intervals within +-2 s, not across a join."""
    truth = np.asarray(truth); joins = np.asarray(joins)
    ibi = np.diff(truth); mid = (truth[1:] + truth[:-1]) / 2
    ok = (ibi > 0.3) & (ibi < 2.0)
    if len(joins):
        crosses = np.array([np.any((joins > a) & (joins < b)) for a, b in zip(truth[:-1], truth[1:])])
        ok &= ~crosses
    out = np.full(len(t), np.nan)
    for i, tt in enumerate(t):
        m = ok & (np.abs(mid - tt) <= 2.0)
        if m.sum() >= 2:
            out[i] = 60.0 / np.median(ibi[m])
    return out


def evaluate_chain(chain, kf_kw=None):
    from rerun_clip import run_core
    from replay import app_beat_rule
    t, rgb = np.array(chain["t"]), np.array(chain["rgb"], float)
    snaps = run_core(t, rgb, rgb[:, 1], "finger", None, lean=True)
    app = np.array([s["bpm"] if s["bpm"] else np.nan for s in snaps])
    beats = app_beat_rule([b for s in snaps for b in s["newBeats"]])
    kf = RateKF(**(kf_kw or {}))
    out_hr, out_shown, bi = np.full(len(t), np.nan), np.zeros(len(t), bool), 0
    for i, tt in enumerate(t):
        while bi < len(beats) and beats[bi] <= tt:
            kf.beat("finger", beats[bi]); bi += 1
        hr, sd, sh = kf.read(tt)
        if hr is not None:
            out_hr[i] = hr; out_shown[i] = sh
    tr = truth_rate(chain["truth_r"], chain["joins"], t)
    valid = np.isfinite(tr)

    def stats(rate, shown):
        m = valid & shown & np.isfinite(rate)
        err = np.abs(rate[m] - tr[m])
        return {"shown": float(np.mean(shown[valid])), "mae": float(err.mean()) if len(err) else None,
                "within5": float(np.mean(err <= 5)) if len(err) else None}

    return {"app": stats(app, np.isfinite(app)), "kalman": stats(out_hr, out_shown),
            "minutes": float(t[-1] / 60), "kf_ops_per_s": kf.ops / t[-1]}


def sweep():
    """Tune q (how fast the rate may change) and the show threshold on the BUT chains (never on John's recordings)."""
    root = HERE.parent / "data" / "datasets" / "butppg-chains"
    files = {"good": sorted(root.glob("1??-good.json"))[:8], "bad": sorted(root.glob("1??-bad.json"))[:6],
             "ramp": [root / "scenario-ramp.json"], "slow": [root / "scenario-slow.json"]}
    chains = {k: [json.loads(f.read_text()) for f in v] for k, v in files.items()}
    print(f"{'q':>4s} {'show sd':>7s} | " + " | ".join(f"{k}: shown err in5" for k in chains))
    for q in (0.5, 2.0, 8.0):
        for sd in (4.0, 6.0, 8.0):
            cells = []
            for k, cs in chains.items():
                rs = [evaluate_chain(c, {"q": q, "show_sd": sd}) for c in cs]
                w = [r["minutes"] for r in rs]
                sh = np.average([r["kalman"]["shown"] for r in rs], weights=w)
                er = [r["kalman"]["mae"] for r in rs if r["kalman"]["mae"] is not None]
                i5 = [r["kalman"]["within5"] for r in rs if r["kalman"]["within5"] is not None]
                cells.append(f"{sh:5.0%} {np.mean(er) if er else float('nan'):4.1f} {np.mean(i5) if i5 else float('nan'):4.0%}")
            print(f"{q:4.1f} {sd:7.1f} | " + " | ".join(cells), flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        return sweep()
    root = HERE.parent / "data" / "datasets" / "butppg-chains"
    sets = {"good": sorted(root.glob("1??-good.json")), "bad": sorted(root.glob("1??-bad.json")),
            "ramp": [root / "scenario-ramp.json"], "slow": [root / "scenario-slow.json"]}
    print(f"{'set':6s} {'min':>5s} | {'APP: shown':>11s} {'error':>7s} {'within 5':>9s} | {'KALMAN: shown':>14s} {'error':>7s} {'within 5':>9s} | KF ops/s")
    for name, files in sets.items():
        rows = [evaluate_chain(json.loads(f.read_text())) for f in files]
        w = np.array([r["minutes"] for r in rows])
        def agg(who, key):
            vals = [(r[who][key], wi) for r, wi in zip(rows, w) if r[who][key] is not None]
            return np.average([v for v, _ in vals], weights=[x for _, x in vals]) if vals else float("nan")
        print(f"{name:6s} {w.sum():5.0f} | {agg('app', 'shown'):11.0%} {agg('app', 'mae'):6.1f}  {agg('app', 'within5'):9.0%} | "
              f"{agg('kalman', 'shown'):14.0%} {agg('kalman', 'mae'):6.1f}  {agg('kalman', 'within5'):9.0%} | {np.mean([r['kf_ops_per_s'] for r in rows]):6.0f}", flush=True)


if __name__ == "__main__":
    main()
