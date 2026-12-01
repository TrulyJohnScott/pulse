"""Replay a recording through the Pulse live algorithm and log every stage to Rerun.

Two inputs, one view:

    uv run --group notebook python notebooks/replay.py clip good-finger [--box X Y W H] [--channel g] [--agg mean]
    uv run --group notebook python notebooks/replay.py rec data/pulse/pulse-2026-11-30-05-53-12 [--watch watch.json]

`clip`: a cut video in ppg-playground/public/clips (decoded with OpenCV; the transform defaults to the app's).
`rec`:  a Pulse app recording (video + frames.csv + beats.csv + session.json): the app's own per-frame colour means,
        the scene and box it used, and the beats it logged live.
The algorithm is the app's own code (app/src/pulseCore.ts in Node). Add --view to open the result in Rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rerun_clip import PLAY, frame_values, run_core, score, settled_pulse, M, ph, qppg  # noqa: E402

GREEN, TREND, TRIG, BEAT, CLOSE, WAIT, GREY, WATCH, APP = (94, 224, 138), (122, 162, 255), (199, 146, 234), (255, 210, 94), (255, 107, 107), (199, 146, 234), (150, 156, 172), (255, 120, 120), (120, 200, 255)
DETECTOR_COLORS = {"baseline (offline)": (200, 200, 200), "MSPTD peaks": (80, 200, 255), "MSPTD onsets": (40, 140, 220), "qppg onsets": (255, 160, 60)}


def app_beat_rule(newbeats):
    """The beats as the app records them: a beat counts only > 0.2 s after the last one."""
    kept = []
    for b in sorted({round(x, 6) for x in newbeats}):
        if not kept or b > kept[-1] + 0.2:
            kept.append(b)
    return np.array(kept)


def replay(name, title, t, rgb, chan, scenes, video, boxes, W, H, truth=None, truth_name="Apple Watch", app_beats=None,
           note="", view=False):
    t = np.asarray(t, float)
    print("running the Pulse algorithm (pulseCore.ts) …", flush=True)
    snaps = run_core(t, rgb, chan, scenes)
    settled = settled_pulse(t, snaps)
    pb = app_beat_rule([b for s in snaps for b in s["newBeats"]])
    truth = None if truth is None else np.asarray(truth, float)
    tin = None if truth is None else truth[(truth >= t[0]) & (truth <= t[-1])]

    rr.init("ppg-playground", spawn=False)
    out = ROOT / "notebooks" / "out" / f"{name}.rrd"
    out.parent.mkdir(exist_ok=True)
    rr.save(out)
    TL = "clip_time"

    # the video, and the analysis box (per frame when it moves)
    if video and Path(video).exists():
        asset = rr.AssetVideo(path=str(video))
        rr.log("video", asset, static=True)
        ts = asset.read_frame_timestamps_nanos()
        rr.send_columns("video", indexes=[rr.TimeColumn(TL, duration=(ts - ts[0]) / 1e9)], columns=rr.VideoFrameReference.columns_nanos(ts))
    bx = np.asarray(boxes, float) * [W, H, W, H]
    if len(bx) == 1:
        rr.log("video/box", rr.Boxes2D(array=bx, array_format=rr.Box2DFormat.XYWH, colors=[GREEN], radii=3), static=True)
    else:
        changes = np.r_[0, np.flatnonzero(np.any(np.diff(bx, axis=0) != 0, axis=1)) + 1]
        for k in changes:
            rr.set_time(TL, duration=float(t[k]))
            rr.log("video/box", rr.Boxes2D(array=[bx[k]], array_format=rr.Box2DFormat.XYWH, colors=[GREEN], labels=[scenes[k]], radii=3))

    def series(path, values, color, label, width=1.5, times=None, points=False, size=4.0):
        rr.log(path, (rr.SeriesPoints(colors=[color], names=[label], marker_sizes=[size]) if points
                      else rr.SeriesLines(colors=[color], names=[label], widths=[width])), static=True)
        tt = t if times is None else np.asarray(times, float)
        v = np.asarray(values, float)
        ok = np.isfinite(v)
        if ok.any():
            rr.send_columns(path, indexes=[rr.TimeColumn(TL, duration=tt[ok])], columns=rr.Scalars.columns(scalars=v[ok]))

    series("signal/value", chan, GREEN, "camera value (green)")
    series("signal/average", [s["trend"] if s["trend"] is not None else np.nan for s in snaps], TREND, "1 s average (live)")
    series("pulse/settled", settled, GREEN, "pulse", 2.0)
    series("pulse/trigger", [s["trigger"] if s["ready"] else np.nan for s in snaps], TRIG, "trigger (55 % of the last 5 s)")
    series("pulse/low", [s["low"] if s["ready"] else np.nan for s in snaps], GREY, "low of 5 s", 1.0)
    series("pulse/high", [s["high"] if s["ready"] else np.nan for s in snaps], GREY, "high of 5 s", 1.0)
    level = lambda times: np.interp(times, t, np.nan_to_num(settled)) if len(times) else np.array([])
    series("pulse/beats_pulse", level(pb), BEAT, "Pulse beat (pulseCore now)", times=pb, points=True, size=6)
    top = float(np.nanmax(settled)) * 1.15 if np.isfinite(settled).any() else 1.0
    if app_beats is not None and len(app_beats):
        series("pulse/beats_app_logged", np.full(len(app_beats), top * 1.1), APP, "beat logged live by the app", times=app_beats, points=True, size=4)
    if tin is not None and len(tin):
        series("pulse/beats_truth", np.full(len(tin), top), WATCH, f"{truth_name} beat", times=tin, points=True, size=5)

    # other detectors on the same values: their beats, toggle them in the legend
    raw = -np.asarray(chan, float)
    fs = (len(t) - 1) / (t[-1] - t[0])
    tu = np.arange(t[0], t[-1], 1 / 30.0)
    ru = np.interp(tu, t, raw)                         # the offline detectors need an even grid
    dets = {"Pulse live (app)": pb}
    nar = ph.bandpass(ru, 30.0, 0.7, 3.5)
    wide = ph.bandpass(ru, 30.0, 0.5, 8.0)
    dets["baseline (offline)"] = ph.detect_beats(tu, nar, 30.0)
    pk, on = M.msptd(wide, 30.0)
    dets["MSPTD peaks"], dets["MSPTD onsets"] = tu[pk], tu[on]
    if qppg is not None:
        dets["qppg onsets"] = tu[qppg(wide, 30.0)]
    for i, (dn, d) in enumerate(dets.items()):
        if dn in DETECTOR_COLORS:
            series(f"pulse/beats_{i}_{dn.split()[0].lower()}", np.full(len(d), top * (0.75 - 0.08 * i)), DETECTOR_COLORS[dn], dn, times=d, points=True, size=3)

    if len(pb) > 1:
        series("rhythm/interval_pulse", np.diff(pb) * 1000, BEAT, "Pulse interval (ms)", times=pb[1:], points=True)
    if tin is not None and len(tin) > 1:
        series("rhythm/interval_truth", np.diff(tin) * 1000, WATCH, f"{truth_name} interval (ms)", times=tin[1:], points=True)
    series("rate/pulse", [s["bpm"] if s["bpm"] is not None else np.nan for s in snaps], BEAT, "Pulse rate shown (bpm)", 2.0)
    if tin is not None and len(tin) > 4:
        series("rate/truth", [60 * 4 / (tin[i] - tin[i - 4]) for i in range(4, len(tin))], WATCH, f"{truth_name}, 4 beats (bpm)", 2.0, times=tin[4:])
    for i, c in enumerate(["on", "notClipping", "fresh", "enough", "regular", "repeats"]):
        series(f"gate/{i}_{c}", [i * 1.5 + (1 if s["checks"][c] else 0) for s in snaps], GREEN if c != "regular" else BEAT, c, 1.5)
    series("gate/9_shown", [9 + (1 if s["shown"] else 0) for s in snaps], BEAT, "rate shown", 2.5)
    sc_code = {"none": 0, "skin": 1, "face": 2, "finger": 3}
    series("gate/scene", [sc_code.get(s, 0) * 0.3 - 1.5 for s in scenes], GREY, "scene (none / skin / face / finger)", 1.0)

    for k, s in enumerate(snaps):
        rr.set_time(TL, duration=float(t[k]))
        for b in s["newBeats"]:
            rr.log("events", rr.TextLog(f"beat assigned at {b:.3f} s ({(t[k] - b) * 1000:.0f} ms after its peak)"))
        if s["found"]:
            rr.log("events", rr.TextLog("pulse found: every check held for 1 s", level="INFO"))
        if s["lost"]:
            rr.log("events", rr.TextLog(f"pulse lost: {s['why']}", level="WARN"))
        if s["step"]:
            rr.log("events", rr.TextLog("lighting step: the averages restart", level="WARN"))
        if not s["ready"] or not s["win"]:
            continue
        tn, lo, hi = s["t"], s["low"], s["high"]
        span = (hi - lo) or 1.0
        X = lambda tt: (tt - (tn - 5)) * 200.0
        Y = lambda v: 200.0 - (v - lo) / span * 160.0
        rr.log("window/pulse", rr.LineStrips2D([[[X(p[0]), Y(p[1])] for p in s["win"]]], colors=[GREEN], radii=1.5))
        rr.log("window/trigger", rr.LineStrips2D([[[0, Y(s["trigger"])], [1000, Y(s["trigger"])]]], colors=[TRIG], radii=0.8))
        rr.log("window/settling", rr.Boxes2D(array=[[X(tn - 0.12), 20, X(tn) - X(tn - 0.12), 190]], array_format=rr.Box2DFormat.XYWH, colors=[(199, 146, 234, 60)]))
        cols = {"beat": BEAT, "wait": WAIT, "close": CLOSE, "off": GREY}
        rr.log("window/peaks", rr.Points2D([[X(p[0]), Y(p[1]) - 8] for p in s["peaks"]], colors=[cols[p[2]] for p in s["peaks"]], radii=4) if s["peaks"] else rr.Clear(recursive=False))
        rr.log("window/below", rr.Points2D([[X(p[0]), Y(p[1])] for p in s["below"]], colors=[GREY], radii=2.5) if s["below"] else rr.Clear(recursive=False))
        if tin is not None:
            wb = [b for b in tin if tn - 5 <= b <= tn]
            rr.log("window/truth", rr.Points2D([[X(b), 12] for b in wb], colors=[WATCH], radii=3) if wb else rr.Clear(recursive=False))

    lines = []
    if tin is not None and len(tin) > 3:
        lines = ["| detector | found | real | F1 | delay | jitter | interval error |", "|---|---|---|---|---|---|---|"]
        for dn, d in dets.items():
            m, f1, ia = score(tin, d)
            f = lambda v, fm: "–" if v is None else format(v, fm)
            lines.append(f"| {dn} | {m['sensitivity']:.0%} | {m['precision']:.0%} | {f1:.3f} | {f(m['delay_ms'], '.0f')} ms | {f(m['jitter_ms'], '.1f')} ms | {f(ia['mae_ms'], '.0f')} ms |")
    shown = np.mean([s["shown"] for s in snaps])
    summary = f"### {title}\n\n{note}\n\nRate shown {shown:.0%} of the time. " + (f"Scored against {truth_name} (150 ms tolerance, each detector's own delay removed).\n\n" + "\n".join(lines) if lines else "No truth beats loaded yet.")
    rr.log("scores", rr.TextDocument(summary, media_type=rr.MediaType.MARKDOWN), static=True)
    print(summary)

    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="video", name="Camera, with the analysis box"),
                rrb.Spatial2DView(origin="window", name="What Pulse sees: the last 5 s", visual_bounds=rrb.VisualBounds2D(x_range=[-10, 1010], y_range=[0, 215])),
                rrb.Tabs(rrb.TextDocumentView(origin="scores", name="Scores"), rrb.TextLogView(origin="events", name="Events")),
                row_shares=[3, 2, 2],
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(origin="signal", name="1 · camera value and its 1 s average"),
                rrb.TimeSeriesView(origin="pulse", name="2 · pulse, trigger; beats: Pulse (yellow), truth (red), others"),
                rrb.TimeSeriesView(origin="rhythm", name="3 · beat-to-beat intervals"),
                rrb.TimeSeriesView(origin="rate", name="4 · rate shown vs truth"),
                rrb.TimeSeriesView(origin="gate", name="5 · the gate (high = passing) and the scene"),
            ),
            column_shares=[2, 3],
        ),
        collapse_panels=False,
    ))
    rr.disconnect()
    print(f"-> {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    if view:
        subprocess.Popen([sys.executable, "-m", "rerun", str(out)])
    return out


def load_recording(prefix: Path):
    """A Pulse app recording: per-frame values, scenes and boxes, the video, and the beats it logged live."""
    prefix = Path(prefix)
    rows = list(csv.DictReader(open(f"{prefix}-frames.csv", newline="")))
    sess = json.load(open(f"{prefix}-session.json"))
    cap = [r.get("capture_t_s") for r in rows]
    use_cap = all(c not in (None, "") for c in cap)
    t = np.array([float(r["capture_t_s"] if use_cap else r["t_s"]) for r in rows])
    rgb = np.array([[float(r["red"]), float(r["green"]), float(r["blue"])] for r in rows])
    scenes = [r["scene"] for r in rows]
    boxes = np.array([[float(r["box_x"]), float(r["box_y"]), float(r["box_w"]), float(r["box_h"])] for r in rows])
    beats = [float(b["t_s"]) for b in csv.DictReader(open(f"{prefix}-beats.csv", newline=""))]
    video = Path(f"{prefix}-video.mp4")
    if not video.exists():
        video = Path(f"{prefix}-video.webm")
    W, H = sess["video"]["width"], sess["video"]["height"]
    return dict(t=t, rgb=rgb, chan=rgb[:, 1], scenes=scenes, boxes=boxes, video=video, W=W, H=H, app_beats=np.array(beats),
                started=sess["started"], camera=sess.get("camera", {}).get("label", ""), clock="capture time" if use_cap else "page time")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("clip"); c.add_argument("clip"); c.add_argument("--box", nargs=4, type=float, default=[0.3, 0.3, 0.4, 0.4])
    c.add_argument("--channel", default="g", choices=["g", "r", "b", "g-r", "g/r"]); c.add_argument("--agg", default="mean", choices=["mean", "median", "trimmed", "unclipped"])
    r = sub.add_parser("rec"); r.add_argument("prefix"); r.add_argument("--name"); r.add_argument("--watch", help="JSON list of truth beat times on this recording's clock")
    for p in (c, r):
        p.add_argument("--view", action="store_true")
    a = ap.parse_args()
    if a.kind == "clip":
        meta = json.loads((PLAY / "clips" / f"{a.clip}.json").read_text())
        rgb, chan, (W, H), _ = frame_values(PLAY / meta["file"], a.box, a.channel, a.agg)
        t = np.arange(len(chan)) / meta["fps"]
        replay(a.clip, meta["title"], t, rgb, chan, ["finger"] * len(t), PLAY / meta["file"], [a.box], W, H,
               truth=meta["truth"]["t"], note=meta.get("why", ""), view=a.view)
    else:
        d = load_recording(Path(a.prefix))
        name = a.name or Path(a.prefix).name
        truth = json.loads(Path(a.watch).read_text()) if a.watch else None
        note = f"{d['camera']} · started {d['started']} · {len(d['t'])} frames on the {d['clock']} clock · {len(d['app_beats'])} beats logged live"
        replay(name, name, d["t"], d["rgb"], d["chan"], d["scenes"], d["video"], d["boxes"], d["W"], d["H"],
               truth=truth, app_beats=d["app_beats"], note=note, view=a.view)


if __name__ == "__main__":
    main()
