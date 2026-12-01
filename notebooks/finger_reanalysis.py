"""Re-analyse the webcam fingertip recordings with other beat detectors, scored against the Apple Watch.

    uv run --group notebook python notebooks/finger_reanalysis.py

For each recording: keep the steady part (frames where the fingertip is on and the green level is near its median,
dropping placement and removal), re-align the watch beats on that part only, then run every detector on the same
values and score it against the watch.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "experiments"))
from replay import load_recording, app_beat_rule  # noqa: E402
from rerun_clip import M, ph, qppg, run_core, score  # noqa: E402
import watch  # noqa: E402

RECS = {"rest": "05-53-12", "recovery 1": "06-02-58", "recovery 2": "06-10-28"}


def steady_mask(t, g, scenes):
    """Fingertip on and green within 40 % of its median: drops placement, removal and lifts."""
    med = np.median(g[np.array(scenes) == "finger"])
    ok = (np.array(scenes) == "finger") & (np.abs(g - med) < 0.4 * med)
    # keep only runs of at least 10 s
    out = np.zeros_like(ok)
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if t[j - 1] - t[i] >= 10:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def detectors(tu, xu, live_beats):
    nar = ph.bandpass(xu, 30.0, 0.7, 3.5)
    wide = ph.bandpass(xu, 30.0, 0.5, 8.0)
    pk, on = M.msptd(wide, 30.0)
    return {
        "Pulse live (app)": live_beats,
        "baseline (offline)": ph.detect_beats(tu, nar, 30.0),
        "MSPTD peaks": tu[pk],
        "MSPTD onsets": tu[on],
        **({"qppg onsets": tu[qppg(wide, 30.0)]} if qppg is not None else {}),
    }


def main():
    w = json.loads((HERE.parent / "data" / "pulse" / "watch_2026-11-30.json").read_text())
    beats_unix = np.array(sorted(b[0] for r in w["hrv"] for b in r["beats"]))
    allrows = []
    for phase, stamp in RECS.items():
        pre = HERE.parent / "data" / "pulse" / f"pulse-2026-11-30-{stamp}"
        d = load_recording(pre)
        t, G = d["t"], d["rgb"][:, 1]
        keep = steady_mask(t, G, d["scenes"])
        # runs of steady frames -> evaluate each run separately (no interpolation across gaps)
        edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
        runs = [(t[a], t[b - 1]) for a, b in zip(edges[::2], edges[1::2])]
        start = datetime.fromisoformat(d["started"].replace("Z", "+00:00")).timestamp()
        coarse = beats_unix - start
        # the live algorithm on the whole recording, as the app ran it
        snaps = run_core(t, d["rgb"], G, d["scenes"])
        live = app_beat_rule([b for s in snaps for b in s["newBeats"]])
        # every detector on each steady run, on a 30 Hz grid
        det_all: dict[str, list] = {}
        span_total = 0.0
        for a, b in runs:
            m = (t >= a) & (t <= b)
            tu = np.arange(a, b, 1 / 30.0)
            xu = np.interp(tu, t[m], -G[m])
            for k, v in detectors(tu, xu, live[(live >= a) & (live <= b)]).items():
                det_all.setdefault(k, []).extend(v)
            span_total += b - a
        dets = {k: np.sort(np.array(v)) for k, v in det_all.items()}
        # re-align the watch on the steady runs, using MSPTD onsets (the most consistent detector here)
        inside = lambda x: np.any([(x >= a) & (x <= b) for a, b in runs], axis=0)
        sel = coarse[inside(coarse)]
        lk = watch.lock_alignment(sel, dets["MSPTD onsets"], search_s=1.5)
        off = lk["offset_s"] if lk and abs(lk["offset_s"]) <= 1.5 else 0.0
        truth = sel + off
        Path(f"{pre}-watch-steady.json").write_text(json.dumps([round(float(v), 4) for v in truth]))
        conf = lk["confidence"] if lk else "none"
        rshift = lk["interval_corr_by_beat_shift"] if lk else {}
        print(f"\n=== {phase} ({stamp}): {len(runs)} steady stretch(es), {span_total:.0f} of {t[-1]:.0f} s kept; "
              f"{len(truth)} watch beats; watch offset {off * 1000:+.0f} ms ({conf}); rhythm r by beat shift {rshift}")
        print(f"{'detector':20s} {'found':>6s} {'real':>6s} {'F1':>6s} {'jitter':>8s} {'interval err':>12s}")
        for k, v in dets.items():
            mm, f1, ia = score(truth, v)
            fmt = lambda x, f: "-" if x is None else format(x, f)
            print(f"{k:20s} {mm['sensitivity']:6.0%} {mm['precision']:6.0%} {f1:6.3f} {fmt(mm['jitter_ms'], '6.1f')} ms {fmt(ia['mae_ms'], '8.0f')} ms")
            allrows.append({"phase": phase, "detector": k, "f1": f1, "found": mm["sensitivity"], "real": mm["precision"],
                            "jitter_ms": mm["jitter_ms"], "ibi_err_ms": ia["mae_ms"], "kept_s": span_total})
    out = HERE / "out" / "finger_reanalysis.json"
    out.write_text(json.dumps(allrows, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
