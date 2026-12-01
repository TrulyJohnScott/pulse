"""Replay a clip through the Pulse live algorithm and log every stage to Rerun.

    uv run --group notebook python notebooks/rerun_clip.py [clip-id] [--box x y w h] [--channel g] [--agg mean] [--view]

The transform (frame -> one value per frame) defaults to exactly what the Pulse app does: the frame scaled so its
long side is 128 px, the centre box (0.3, 0.3, 0.4, 0.4), the mean of each colour. The algorithm is the app's own
code (app/src/pulseCore.ts, run in Node), so every beat, check and rate here is what the app would have shown.

Writes notebooks/out/<clip>.rrd; --view opens it in the Rerun viewer.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = Path(__file__).resolve().parents[1]
PLAY = ROOT.parent / "ppg-playground" / "public"
TOOLS = ROOT / "notebooks" / "tools"
sys.path.insert(0, str(ROOT))  # pulse_harmony/ at the repo root
sys.path.insert(0, str(ROOT / "experiments"))
import pulse_harmony as ph  # noqa: E402
from pulse_harmony import msptd as M  # noqa: E402
try:  # qppg is GPL (PhysioNet toolbox port) and lives outside this MIT repo; its rows are skipped without it
    from qppg import qppg  # noqa: E402
except ImportError:
    qppg = None

LONG = 128  # the app analyses each frame with its long side this many pixels
GREEN, TREND, TRIG, BEAT, CLOSE, WAIT, GREY, WATCH = (94, 224, 138), (122, 162, 255), (199, 146, 234), (255, 210, 94), (255, 107, 107), (199, 146, 234), (150, 156, 172), (255, 120, 120)


# ---------------------------------------------------------------- the transform: frame -> values
def frame_values(path: Path, box, channel: str, agg: str):
    """Per frame: mean R, G, B of the box at the app's analysis resolution, plus the chosen channel value."""
    cap = cv2.VideoCapture(str(path))
    rgb, chan = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        fw, fh = (LONG, round(LONG * h / w)) if w >= h else (round(LONG * w / h), LONG)
        small = cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(float)  # RGB
        x0, y0 = int(np.floor(box[0] * fw)), int(np.floor(box[1] * fh))
        bw, bh = max(2, round(box[2] * fw)), max(2, round(box[3] * fh))
        px = small[y0:y0 + bh, x0:x0 + bw].reshape(-1, 3)
        if agg == "median":
            m = np.median(px, 0)
        elif agg == "trimmed":
            lo, hi = np.percentile(px, [10, 90], axis=0)
            m = np.array([px[(px[:, c] >= lo[c]) & (px[:, c] <= hi[c]), c].mean() for c in range(3)])
        elif agg == "unclipped":
            keep = (px.max(1) < 250) & (px.min(1) > 2)
            m = px[keep].mean(0) if keep.any() else px.mean(0)
        else:
            m = px.mean(0)
        r, g, b = m
        chan.append({"r": r, "g": g, "b": b, "g-r": g - r, "g/r": g / max(r, 1e-6) * 100}[channel])
        rgb.append(m)
    return np.array(rgb), np.array(chan), (w, h), (fw, fh)


def run_core(t, rgb, chan, scene="finger", options=None, lean=False):
    """`scene` is one scene for every frame, or a list with one per frame."""
    scenes = [scene] * len(t) if isinstance(scene, str) else list(scene)
    src, mjs = ROOT / "app" / "src" / "pulseCore.ts", TOOLS / "pulseCore.mjs"
    if not mjs.exists() or mjs.stat().st_mtime < src.stat().st_mtime:   # always run the app's current code
        subprocess.run(["npx", "esbuild", str(src), "--format=esm", "--platform=node", f"--outfile={mjs}"],
                       cwd=ROOT / "app", check=True, shell=sys.platform == "win32", capture_output=True)
    frames = [{"t": float(tt), "r": float(c[0]), "g": float(v), "b": float(c[2]), "scene": sc} for tt, c, v, sc in zip(t, rgb, chan, scenes)]
    out = subprocess.run(["node", str(TOOLS / "run_core.mjs")], input=json.dumps({"frames": frames, "options": options, "lean": lean}), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def settled_pulse(t, snaps, delay_s=0.6):
    """Each frame's pulse value once its 1 s average is complete (read from a snapshot ~0.6 s later)."""
    out = np.full(len(t), np.nan)
    for k in range(len(t)):
        j = min(len(snaps) - 1, int(np.searchsorted(t, t[k] + delay_s)))
        w = snaps[j]["win"]
        if w:
            wt = np.array([p[0] for p in w]); wv = np.array([p[1] for p in w])
            i = np.argmin(np.abs(wt - t[k]))
            if abs(wt[i] - t[k]) < 1e-6:
                out[k] = wv[i]
    return out


def score(ref, det):
    m = ph.match_beats(np.asarray(ref), np.asarray(det), tol_s=0.15)
    f1 = 2 * m["sensitivity"] * m["precision"] / (m["sensitivity"] + m["precision"]) if m["n_matched"] else 0.0
    ia = ph.interval_agreement(m["pairs"])
    return m, f1, ia


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", nargs="?", default="good-finger")
    ap.add_argument("--box", nargs=4, type=float, default=[0.3, 0.3, 0.4, 0.4], metavar=("X", "Y", "W", "H"))
    ap.add_argument("--channel", default="g", choices=["g", "r", "b", "g-r", "g/r"])
    ap.add_argument("--agg", default="mean", choices=["mean", "median", "trimmed", "unclipped"])
    ap.add_argument("--view", action="store_true", help="open the result in the Rerun viewer")
    a = ap.parse_args()

    meta = json.loads((PLAY / "clips" / f"{a.clip}.json").read_text())
    video = PLAY / meta["file"]
    fps = meta["fps"]
    print(f"{meta['title']}: reading {meta['frames']} frames …", flush=True)
    rgb, chan, (W, H), (FW, FH) = frame_values(video, a.box, a.channel, a.agg)
    t = np.arange(len(chan)) / fps
    print("running the Pulse algorithm (pulseCore.ts) …", flush=True)
    snaps = run_core(t, rgb, chan)
    settled = settled_pulse(t, snaps)
    watch = np.array(meta["truth"]["t"])
    watch_in = watch[(watch >= t[0]) & (watch <= t[-1])]
    # the beats as the app records them: after a lost pulse the algorithm re-finds peaks still on screen, so a beat
    # counts only if it comes more than 0.2 s after the last one (the app's recording rule)
    pulse_beats = []
    for b in sorted({round(b, 6) for s in snaps for b in s["newBeats"]}):
        if not pulse_beats or b > pulse_beats[-1] + 0.2:
            pulse_beats.append(b)

    # ---------------------------------------------------------------- rerun
    rr.init("ppg-playground", spawn=False)
    out = ROOT / "notebooks" / "out" / f"{a.clip}.rrd"
    out.parent.mkdir(exist_ok=True)
    rr.save(out)
    TL = "clip_time"

    # the camera video, full resolution, and the analysis box on it
    asset = rr.AssetVideo(path=str(video))
    rr.log("video", asset, static=True)
    ts_ns = asset.read_frame_timestamps_nanos()
    n = min(len(ts_ns), len(t))
    rr.send_columns("video", indexes=[rr.TimeColumn(TL, duration=t[:n])], columns=rr.VideoFrameReference.columns_nanos(ts_ns[:n]))
    bx = [a.box[0] * W, a.box[1] * H, a.box[2] * W, a.box[3] * H]
    rr.log("video/box", rr.Boxes2D(array=[bx], array_format=rr.Box2DFormat.XYWH, colors=[GREEN], labels=[f"analysis box · {a.channel} · {a.agg}"], radii=4), static=True)

    def series(path, values, color, name, width=1.5, times=None, points=False, size=4.0):
        if points:
            rr.log(path, rr.SeriesPoints(colors=[color], names=[name], marker_sizes=[size]), static=True)
        else:
            rr.log(path, rr.SeriesLines(colors=[color], names=[name], widths=[width]), static=True)
        tt = t if times is None else np.asarray(times)
        v = np.asarray(values, float)
        ok = np.isfinite(v)
        if ok.any():
            rr.send_columns(path, indexes=[rr.TimeColumn(TL, duration=tt[ok])], columns=rr.Scalars.columns(scalars=v[ok]))

    # 1 the camera value and its live 1 s average
    series("signal/value", chan, GREEN, f"camera {a.channel} (box {a.agg})")
    series("signal/average", [s["trend"] if s["trend"] is not None else np.nan for s in snaps], TREND, "1 s average (live, edge of window)")
    # 2 the pulse, the trigger, beats
    series("pulse/live", [s["pulse"] if s["ready"] else np.nan for s in snaps], (60, 140, 95), "pulse at the newest frame (live)", 1.0)
    series("pulse/settled", settled, GREEN, "pulse, once its average is complete", 2.0)
    series("pulse/trigger", [s["trigger"] if s["ready"] else np.nan for s in snaps], TRIG, "trigger (55 % of the last 5 s)")
    series("pulse/low", [s["low"] if s["ready"] else np.nan for s in snaps], GREY, "low of the last 5 s", 1.0)
    series("pulse/high", [s["high"] if s["ready"] else np.nan for s in snaps], GREY, "high of the last 5 s", 1.0)
    pb = np.array(pulse_beats)
    series("pulse/beats_pulse", np.interp(pb, t, np.nan_to_num(settled)), BEAT, "Pulse beat", times=pb, points=True, size=6)
    top = np.nanmax(settled) * 1.15 if np.isfinite(settled).any() else 1
    series("pulse/beats_watch", np.full(len(watch_in), top), WATCH, "Apple Watch beat", times=watch_in, points=True, size=5)
    # 3 rhythm: beat-to-beat intervals and the rate
    if len(pb) > 1:
        series("rhythm/interval_pulse", np.diff(pb) * 1000, BEAT, "Pulse interval (ms)", times=pb[1:], points=True)
    if len(watch_in) > 1:
        series("rhythm/interval_watch", np.diff(watch_in) * 1000, WATCH, "watch interval (ms)", times=watch_in[1:], points=True)
    series("rate/pulse", [s["bpm"] if s["bpm"] is not None else np.nan for s in snaps], BEAT, "Pulse rate shown (bpm)", 2.0)
    wb = watch_in
    wr = [60 * 4 / (wb[i] - wb[i - 4]) for i in range(4, len(wb))]
    series("rate/watch", wr, WATCH, "watch rate, 4 beats (bpm)", 2.0, times=wb[4:])
    # 4 the gate: each check as 0/1, stacked
    checks = ["on", "notClipping", "fresh", "enough", "regular", "repeats"]
    for i, c in enumerate(checks):
        series(f"gate/{i}_{c}", [i * 1.5 + (1 if s["checks"][c] else 0) for s in snaps], GREEN if c != "regular" else BEAT, c, 1.5)
    series("gate/9_shown", [len(checks) * 1.5 + (1 if s["shown"] else 0) for s in snaps], BEAT, "rate shown", 2.5)

    # events and the app's own 5 s window at every frame
    for k, s in enumerate(snaps):
        rr.set_time(TL, duration=float(t[k]))
        for b in s["newBeats"]:
            rr.log("events", rr.TextLog(f"beat assigned at {b:.3f} s ({(t[k] - b) * 1000:.0f} ms after its peak)", level="INFO"))
        if s["found"]:
            rr.log("events", rr.TextLog("pulse found: every check held for 1 s, rate shown", level="INFO"))
        if s["lost"]:
            rr.log("events", rr.TextLog(f"pulse lost: {s['why']}", level="WARN"))
        if s["step"]:
            rr.log("events", rr.TextLog("lighting step: the averages restart", level="WARN"))
        if not s["ready"] or not s["win"]:
            continue
        tn = s["t"]; lo, hi = s["low"], s["high"]; span = (hi - lo) or 1.0
        X = lambda tt: (tt - (tn - 5)) * 200.0
        Y = lambda v: 200.0 - (v - lo) / span * 160.0
        wpts = [[X(p[0]), Y(p[1])] for p in s["win"]]
        rr.log("window/pulse", rr.LineStrips2D([wpts], colors=[GREEN], radii=1.5))
        rr.log("window/trigger", rr.LineStrips2D([[[0, Y(s["trigger"])], [1000, Y(s["trigger"])]]], colors=[TRIG], radii=0.8, labels=["trigger 55 %"]))
        rr.log("window/settling", rr.Boxes2D(array=[[X(tn - 0.12), 20, X(tn) - X(tn - 0.12), 190]], array_format=rr.Box2DFormat.XYWH, colors=[(199, 146, 234, 60)]))
        cols = {"beat": BEAT, "wait": WAIT, "close": CLOSE, "off": GREY}
        if s["peaks"]:
            rr.log("window/peaks", rr.Points2D([[X(p[0]), Y(p[1]) - 8] for p in s["peaks"]], colors=[cols[p[2]] for p in s["peaks"]], radii=4))
        else:
            rr.log("window/peaks", rr.Clear(recursive=False))
        rr.log("window/below", rr.Points2D([[X(p[0]), Y(p[1])] for p in s["below"]], colors=[GREY], radii=2.5) if s["below"] else rr.Clear(recursive=False))
        wbeats = [b for b in watch_in if tn - 5 <= b <= tn]
        rr.log("window/watch", rr.Points2D([[X(b), 12] for b in wbeats], colors=[WATCH], radii=3) if wbeats else rr.Clear(recursive=False))
        rr.log("window/label", rr.TextDocument(f"{'%.0f bpm' % s['bpm'] if s['bpm'] else '--'} · steady {s['ac']:.2f} · {s['why'] or 'pulse locked'}"))

    # scores against the watch: the Pulse algorithm and the offline detectors on the same values
    raw = -chan if a.channel in ("g", "r", "b", "g/r") else -chan
    lines = ["| detector | found | real | F1 | delay | jitter | interval error |", "|---|---|---|---|---|---|---|"]
    fsr = fps
    dets = {"Pulse live (app)": pb}
    nar = ph.bandpass(raw, fsr, 0.7, 3.5)
    wide = ph.bandpass(raw, fsr, 0.5, 8.0)
    dets["baseline (offline)"] = ph.detect_beats(t, nar, fsr)
    pk, on = M.msptd(wide, fsr)
    dets["MSPTD peaks"] = t[pk]; dets["MSPTD onsets"] = t[on]
    if qppg is not None:
        dets["qppg onsets"] = t[qppg(wide, fsr)]
    for name, d in dets.items():
        m, f1, ia = score(watch_in, d)
        f = lambda v, fm: "–" if v is None else format(v, fm)
        lines.append(f"| {name} | {m['sensitivity']:.0%} | {m['precision']:.0%} | {f1:.3f} | {f(m['delay_ms'], '.0f')} ms | {f(m['jitter_ms'], '.1f')} ms | {f(ia['mae_ms'], '.0f')} ms |")
    table = "\n".join(lines)
    rr.log("scores", rr.TextDocument(f"### {meta['title']}\n\nScored against the Apple Watch beats (tolerance 150 ms; each detector's constant delay removed).\n\n" + table, media_type=rr.MediaType.MARKDOWN), static=True)
    print(table)

    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="video", name="Camera, with the analysis box"),
                rrb.Spatial2DView(origin="window", name="What Pulse sees: the last 5 s",
                                  visual_bounds=rrb.VisualBounds2D(x_range=[-10, 1010], y_range=[0, 215])),
                rrb.Tabs(rrb.TextLogView(origin="events", name="Events"), rrb.TextDocumentView(origin="scores", name="Scores")),
                row_shares=[3, 2, 2],
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(origin="signal", name="1 · camera value and its 1 s average"),
                rrb.TimeSeriesView(origin="pulse", name="2 · pulse, trigger, beats (yellow) vs watch (red)"),
                rrb.TimeSeriesView(origin="rhythm", name="3 · beat-to-beat intervals"),
                rrb.TimeSeriesView(origin="rate", name="4 · rate shown vs watch"),
                rrb.TimeSeriesView(origin="gate", name="5 · the gate: each check (high = passing)"),
            ),
            column_shares=[2, 3],
        ),
        collapse_panels=False,
    ))
    rr.disconnect()
    print(f"-> {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    if a.view:
        subprocess.Popen([sys.executable, "-m", "rerun", str(out)])


if __name__ == "__main__":
    main()
