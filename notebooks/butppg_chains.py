"""Chain BUT PPG's 10 s fingertip records into long, seamless signals, and run the Pulse algorithm on them.

    uv run --group notebook python notebooks/butppg_chains.py

Why chain: one 10 s record is 8-15 beats; the live algorithm needs a few seconds to trust a pulse, and looping one
record would repeat the same beats. A person's different records, spliced, give minutes of new beats.

Uses the subjects with the camera's red, green and blue means (132-149): exactly what Pulse measures.
Each record is cut at beat feet (MSPTD onsets of the green pulse), so a piece is whole beats.
The splice, each join, the same for all three colours:
  - intervals: if the first beat interval of B differs from A's last by more than 15 %, drop B's first beat (twice at most)
  - level: B is shifted to meet A at the join, the shift fading out over 1.5 s
  - pulse size: B's swings are scaled to A's last beat at the join, relaxing to their own size over 2 s
  - a 0.1 s raised-cosine blend at the join, where the foot is slow and smooth
Truth: each record's ECG R-peaks, moved onto the chain clock. Every join is listed; scoring skips +-1 s around it.

Each chain is scored twice: as recorded (red often sits at ~250, the app's clipping limit, because that phone's
flash was not exposure-controlled as "Prep for finger" does) and with red held at 200, to test beats and the
rest of the gate.
Outputs data/datasets/butppg-chains/<subject>-<good|bad>.json: {t, rgb, truth_r, joins, pieces[...]}.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "experiments"))  # HERE.parent: pulse_harmony/ at the repo root
import butppg as B  # noqa: E402
from rerun_clip import run_core, score  # noqa: E402
from replay import app_beat_rule  # noqa: E402
from pulse_harmony import msptd as M  # noqa: E402
import pulse_harmony as ph  # noqa: E402

FS = 30.0
OUT = B.ROOT / "data" / "datasets" / "butppg-chains"


def feet(g):
    """Beat feet of the green brightness: the minima of the up-pointing pulse before each rise."""
    pulse = ph.bandpass(-(g - g.mean()), FS, 0.5, 8.0)
    _, on = M.msptd(pulse, FS)
    return on


def ecg_offset(t, g, rr):
    """The delay that best lines a train of ECG beats up with the green pulse's peaks (waveform correlation)."""
    if len(rr) < 3:
        return 0.0
    pulse = ph.bandpass(-(g - g.mean()), FS, 0.5, 8.0)
    pulse = (pulse - pulse.mean()) / (pulse.std() + 1e-12)
    period = float(np.median(np.diff(rr)))
    best, bd = -9.0, 0.0
    for d in np.arange(0.0, period, 0.01):
        ref = np.zeros_like(t)
        for b in rr + d:
            ref += np.exp(-((t - b) / 0.05) ** 2)
        c = float(np.corrcoef(pulse, ref)[0, 1]) if ref.std() > 0 else -9.0
        if c > best:
            best, bd = c, d
    return float(bd)


def splice_chain(ids):
    rgb_all, t_all, truth, joins, pieces = [], [], [], [], []
    clock, tail = 0.0, None                     # tail: (last rgb level, last beat swing per colour, last interval)
    for rid in ids:
        t, x, rr, row = B.load(rid)
        if x.ndim != 2:
            continue
        f = feet(x[:, 1])
        f = f[(f > 3) & (f < len(x) - 3)]
        if len(f) < 4:
            continue
        a, b = 0, len(f) - 1
        if tail is not None:
            for _ in range(2):
                if b - a > 3 and abs((f[a + 1] - f[a]) / FS - tail[2]) / tail[2] > 0.15:
                    a += 1
        seg = x[f[a]:f[b] + 1].copy()
        st = np.arange(len(seg)) / FS
        if tail is not None:
            lvl, swing_a, _ = tail
            first = seg[: f[min(a + 1, b)] - f[a] + 1]
            swing_b = np.ptp(first, axis=0)
            base = seg[0].copy()
            k = np.where(swing_b > 0, swing_a / np.maximum(swing_b, 1e-9), 1.0)
            gain = 1 + (k[None, :] - 1) * np.exp(-st / 2.0)[:, None]
            seg = base + (seg - base) * gain                                         # pulse size meets, relaxes
            seg = seg + (lvl - seg[0])[None, :] * np.exp(-st / 1.5)[:, None]          # level meets, fades
            n = min(3, len(seg)); w = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n)))[:, None]
            seg[:n] = (1 - w) * lvl + w * seg[:n]
            joins.append(clock)
        t0 = f[a] / FS
        # BUT PPG's phone and ECG were not started in sync: each record has its own ECG->pulse offset. Find it
        # from the waveform itself (green pulse vs a train of ECG beats), not from any beat detector, and move
        # the truth onto the pulse peaks.
        d_off = ecg_offset(t, x[:, 1], rr)
        rr = rr + d_off
        tr = rr[(rr >= t0) & (rr <= f[b] / FS)] - t0 + clock
        truth.extend(tr.tolist())
        t_all.extend((clock + st).tolist())
        rgb_all.extend(seg.tolist())
        pieces.append({"id": rid, "t0": clock, "t1": clock + st[-1], "hr": row["hr"], "quality": row["quality"], "motion": row["motion"], "ecg_offset_s": d_off})
        tail = (seg[-1].copy(), np.ptp(seg[-(f[b] - f[b - 1]) - 1:], axis=0), (f[b] - f[b - 1]) / FS)
        clock += st[-1] + 1 / FS
    return {"t": t_all, "rgb": rgb_all, "truth_r": truth, "joins": joins, "pieces": pieces}


def evaluate(chain, opts=None, red_override=None):
    t, rgb = np.array(chain["t"]), np.array(chain["rgb"], float)
    if red_override is not None:
        rgb = rgb.copy(); rgb[:, 0] = red_override
    snaps = run_core(t, rgb, rgb[:, 1], "finger", opts, lean=True)
    beats = app_beat_rule([b for s in snaps for b in s["newBeats"]])
    joins = np.array(chain["joins"])
    away = lambda x: np.all(np.abs(np.asarray(x)[:, None] - joins[None, :]) > 1.0, axis=1) if len(joins) and len(x) else np.ones(len(x), bool)
    truth = np.array(chain["truth_r"])
    # the pulse reaches the fingertip 0.3-0.5 s after the ECG beat: find that delay first (0-0.8 s), then match
    tr, bt = truth[away(truth)], (beats[away(beats)] if len(beats) else beats)
    if len(bt) and len(tr):
        ds = np.arange(0.0, 0.8, 0.01)
        hits = [np.sum(np.min(np.abs(bt[:, None] - (tr[None, :] + d)), axis=1) < 0.1) for d in ds]
        delay = float(ds[int(np.argmax(hits))])
    else:
        delay = 0.0
    m = ph.match_beats(tr + delay, bt, tol_s=0.15, max_delay_s=0.15)
    f1 = 2 * m["sensitivity"] * m["precision"] / (m["sensitivity"] + m["precision"]) if m["n_matched"] else 0.0
    shown = np.array([s["shown"] for s in snaps])
    rates = np.array([s["bpm"] if s["bpm"] else np.nan for s in snaps])
    err = []
    for p in chain["pieces"]:
        mm = (t >= p["t0"] + 1) & (t <= p["t1"]) & np.isfinite(rates)
        if mm.any() and p["hr"]:
            err.append(np.abs(rates[mm] - p["hr"]).mean())
    clip = float(np.mean(rgb[:, 0] >= 250))
    return {"f1": f1, "found": m["sensitivity"], "real": m["precision"], "delay_s": delay, "shown": float(shown.mean()),
            "rate_err": float(np.mean(err)) if err else None, "minutes": float(t[-1] / 60), "red_clipping": clip}


def main():
    T = B.table()
    OUT.mkdir(parents=True, exist_ok=True)
    fin = sorted([r for r in T.values() if r["finger"] and int(r["subject"]) >= 132], key=lambda r: r["id"])
    by = defaultdict(lambda: {"good": [], "bad": []})
    for r in fin:
        by[r["subject"]]["good" if r["quality"] == 1 else "bad"].append(r["id"])
    rows = []
    for sub, d in sorted(by.items()):
        for kind in ("good", "bad"):
            if len(d[kind]) < 4:
                continue
            path = OUT / f"{sub}-{kind}.json"
            if path.exists():
                chain = json.loads(path.read_text())
            else:
                chain = splice_chain(d[kind])
                if len(chain["t"]) < 300:
                    continue
                path.write_text(json.dumps(chain))
            as_rec = evaluate(chain)
            no_clip = evaluate(chain, red_override=200.0)
            rows.append({"subject": sub, "kind": kind, "pieces": len(chain["pieces"]), "as_recorded": as_rec, "red_held": no_clip})
            f = lambda v: "-" if v is None else f"{v:.1f}"
            print(f"{sub} {kind:4s} {len(chain['pieces']):3d} pieces {as_rec['minutes']:5.1f} min | red>=250 {as_rec['red_clipping']:4.0%} | "
                  f"as recorded: shown {as_rec['shown']:4.0%} F1 {as_rec['f1']:.2f} | red held: shown {no_clip['shown']:4.0%} "
                  f"F1 {no_clip['f1']:.2f} (found {no_clip['found']:.0%}, real {no_clip['real']:.0%}, delay {no_clip['delay_s']:.2f} s) rate err {f(no_clip['rate_err'])} bpm", flush=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    for kind in ("good", "bad"):
        k = [r for r in rows if r["kind"] == kind]
        if not k:
            continue
        w = np.array([r["as_recorded"]["minutes"] for r in k])
        av = lambda key, sub: np.average([r[sub][key] for r in k], weights=w)
        print(f"\n{kind.upper()} ({len(k)} people, {w.sum():.0f} min): as recorded shown {av('shown', 'as_recorded'):.0%} F1 {av('f1', 'as_recorded'):.2f} | "
              f"red held shown {av('shown', 'red_held'):.0%} F1 {av('f1', 'red_held'):.2f}")


if __name__ == "__main__":
    main()
