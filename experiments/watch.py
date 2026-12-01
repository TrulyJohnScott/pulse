"""Pull Apple Watch heart data for one capture session out of an Apple Health export.

Works with watches without ECG (e.g. Apple Watch SE). Two kinds of data:

  heart rate   HKQuantityTypeIdentifierHeartRate records. Every few minutes normally,
               about every 5 s during a Workout.
  beat times   HKQuantityTypeIdentifierHeartRateVariabilitySDNN records carry a list of
               <InstantaneousBeatsPerMinute bpm=".." time="h:mm:ss.SS PM"/>, one per beat
               from the watch's optical sensor. A Mindfulness (Breathe) session of a minute
               or more produces one.

    uv run python watch.py sessions/<session> path/to/export.zip

Reads export.zip (or the unzipped export.xml) and writes the records that overlap
the session into the session folder:

  watch_hr.csv      unix_time, t_s, bpm, source
  watch_beats.csv   unix_time, t_s, inst_bpm, hrv_record (index), sdnn_ms

t_s comes from the session's clock_pairs (laptop wall clock), so it is only as
good as the two clocks. analyze_pilot.py refines it by matching watch beats to
camera pulse peaks (see refine_offset).
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

HR = "HKQuantityTypeIdentifierHeartRate"
HRV = "HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
DATE_FMT = "%Y-%m-%d %H:%M:%S %z"
BEAT_FMTS = ("%I:%M:%S.%f %p", "%H:%M:%S.%f", "%I:%M:%S %p", "%H:%M:%S")


# ---------- parsing ----------

def parse_beat_time(text: str, anchor: datetime) -> datetime:
    """A beat's clock time ("9:41:02.54 PM" or "21:41:02.54") on the anchor's date and
    timezone, moved by a day if that puts it more than 12 h from the anchor."""
    s = " ".join(text.replace(" ", " ").replace("\xa0", " ").split())
    for fmt in BEAT_FMTS:
        try:
            tod = datetime.strptime(s, fmt)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"unrecognised beat time {text!r}")
    dt = anchor.replace(hour=tod.hour, minute=tod.minute, second=tod.second, microsecond=tod.microsecond)
    if dt - anchor > timedelta(hours=12):
        dt -= timedelta(days=1)
    elif anchor - dt > timedelta(hours=12):
        dt += timedelta(days=1)
    return dt


@contextmanager
def open_export(path: Path):
    path = Path(path)
    if path.is_dir():
        path = path / "export.xml"
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next((n for n in z.namelist() if n.endswith("/export.xml") or n == "export.xml"), None)
            if name is None:
                raise SystemExit(f"{path}: no export.xml inside")
            with z.open(name) as f:
                yield f
    else:
        with open(path, "rb") as f:
            yield f


def read_export(path: Path, t_lo: float, t_hi: float):
    """Heart-rate samples and HRV beat lists with any part inside [t_lo, t_hi] (unix s).

    Streams the XML, so a multi-GB export.xml is fine.
    """
    hr, hrv = [], []
    with open_export(path) as f:
        ctx = ET.iterparse(f, events=("start", "end"))
        _, root = next(ctx)
        for ev, el in ctx:
            if ev != "end" or el.tag != "Record":
                continue
            typ = el.get("type")
            if typ in (HR, HRV):
                start = datetime.strptime(el.get("startDate"), DATE_FMT)
                end = datetime.strptime(el.get("endDate"), DATE_FMT)
                if end.timestamp() >= t_lo and start.timestamp() <= t_hi:
                    src = el.get("sourceName", "")
                    if typ == HR:
                        hr.append({"unix_time": start.timestamp(), "bpm": float(el.get("value")), "source": src})
                    else:
                        beats = [(parse_beat_time(b.get("time"), start).timestamp(), float(b.get("bpm")))
                                 for b in el.iter("InstantaneousBeatsPerMinute")]
                        hrv.append({"start": start.timestamp(), "end": end.timestamp(),
                                    "sdnn_ms": float(el.get("value")), "source": src, "beats": beats})
            root.clear()  # drop finished records; keeps memory flat
    hr.sort(key=lambda r: r["unix_time"])
    hrv.sort(key=lambda r: r["start"])
    return hr, hrv


# ---------- session clock ----------

def unix_to_session(meta: dict):
    """Linear map unix time -> session t_s from the start/stop clock pairs."""
    cp = meta["clock_pairs"]
    t = np.array([p["t_s"] for p in cp])
    u = np.array([p["unix_time"] for p in cp])
    if len(cp) >= 2 and np.ptp(u) > 1:
        a, b = np.polyfit(u, t, 1)
    else:
        a, b = 1.0, float(t[0] - u[0])
    return lambda x: a * np.asarray(x, float) + b


def session_window(meta: dict) -> tuple[float, float]:
    u = [p["unix_time"] for p in meta["clock_pairs"]]
    return min(u), max(u)


# ---------- alignment ----------

def refine_offset(events_t, peaks_t, search_s=2.0, step_s=0.002):
    """Shift `events_t` by the offset in [-search_s, search_s] that gives the most
    consistent delay to the nearest peak in `peaks_t`.

    Score = mean |delay - median delay|. Beats are nearly periodic, so a shift by
    one beat can also fit; `ambiguity` = best score / best score at least 0.4 beat
    away (near 1 = ambiguous, small = clear). Heart-rate variation, e.g. from paced
    breathing, makes the true offset stand out.
    """
    ev, pk = np.asarray(events_t, float), np.asarray(peaks_t, float)
    if len(ev) < 5 or len(pk) < 5:
        return None
    rr = float(np.median(np.diff(pk)))
    offs = np.arange(-search_s, search_s + step_s / 2, step_s)
    scores = np.full(offs.size, np.inf)
    delays = np.zeros(offs.size)
    for i, off in enumerate(offs):
        e = ev + off
        e = e[(e > pk[0]) & (e < pk[-1])]
        if len(e) < 5:
            continue
        j = np.clip(np.searchsorted(pk, e), 1, len(pk) - 1)
        near = np.where(np.abs(pk[j] - e) < np.abs(pk[j - 1] - e), pk[j], pk[j - 1])
        d = near - e
        delays[i] = np.median(d)
        scores[i] = np.mean(np.abs(d - delays[i]))
    if not np.isfinite(scores).any():
        return None
    b = int(np.argmin(scores))
    total = offs + delays                       # full shift implied by each trial offset
    far = np.abs(total - total[b]) >= 0.4 * rr  # pairs beats with different peaks
    alt = float(scores[far].min()) if far.any() and np.isfinite(scores[far]).any() else np.inf
    eps = 1e-4  # 0.1 ms floor so a perfect fit doesn't divide by zero
    return {"offset_s": float(total[b]), "jitter_ms": round(float(scores[b]) * 1e3, 1),
            "ambiguity": round(float((scores[b] + eps) / (alt + eps)), 3) if np.isfinite(alt) else None,
            "beat_period_s": round(rr, 3)}


def beat_residuals(events_t, peaks_t, offset_s):
    """Signed gap (s) from each shifted event to its nearest peak; NaN outside the peak span."""
    ev, pk = np.asarray(events_t, float) + offset_s, np.asarray(peaks_t, float)
    out = np.full(ev.size, np.nan)
    if len(pk) < 2:
        return out
    j = np.clip(np.searchsorted(pk, ev), 1, len(pk) - 1)
    near = np.where(np.abs(pk[j] - ev) < np.abs(pk[j - 1] - ev), pk[j], pk[j - 1])
    ok = (ev >= pk[0]) & (ev <= pk[-1])
    out[ok] = (near - ev)[ok]
    return out


def covered_beats(events_t, peaks_t, offset_s, half_s=3.0):
    """True where the reference is healthy around a shifted event: within +-half_s it
    has about as many peaks as there are events (0.8x to 1.25x). Where the camera
    signal drops out, unmatched watch beats say nothing about the alignment."""
    ev, pk = np.asarray(events_t, float) + offset_s, np.asarray(peaks_t, float)
    n_ev = np.searchsorted(ev, ev + half_s) - np.searchsorted(ev, ev - half_s)
    n_pk = np.searchsorted(pk, ev + half_s) - np.searchsorted(pk, ev - half_s)
    return (n_pk >= 0.8 * n_ev) & (n_pk <= 1.25 * n_ev)


def interval_correlation(events_t, peaks_t, offset_s, tol_s=0.12, max_rr_s=1.5):
    """Correlation of beat-to-beat intervals between events and their matched peaks.

    Heart rate speeds up and slows down (breathing, RSA); that pattern only lines
    up at the true offset, so this separates offsets one beat apart even when the
    rate is steady enough that nearest-peak gaps cannot.
    """
    ev, pk = np.asarray(events_t, float) + offset_s, np.asarray(peaks_t, float)
    if len(ev) < 5 or len(pk) < 5:
        return None, 0
    j = np.clip(np.searchsorted(pk, ev), 1, len(pk) - 1)
    near = np.where(np.abs(pk[j] - ev) < np.abs(pk[j - 1] - ev), pk[j], pk[j - 1])
    m = np.abs(near - ev) < tol_s
    e, p = ev[m], near[m]
    de, dp = np.diff(e), np.diff(p)
    pos = (de > 0) & (de < max_rr_s)
    if pos.sum() < 10:
        return None, int(pos.sum())
    # single-beat intervals only: an interval spanning a skipped beat is ~2x long and
    # would dominate the correlation at every offset
    lim = 1.4 * np.median(de[pos])
    ok = pos & (de < lim) & (dp > 0) & (dp < lim)
    if ok.sum() < 10 or np.std(de[ok]) == 0 or np.std(dp[ok]) == 0:
        return None, int(ok.sum())
    return float(np.corrcoef(de[ok], dp[ok])[0, 1]), int(ok.sum())


def lock_alignment(events_t, peaks_t, win_s=20.0, step_s=5.0, search_s=2.0, tol_s=0.08):
    """Find the stretch where watch beats lock onto camera peaks most clearly, then
    check that its offset holds wherever the camera signal is present.

    Clocks drift by tens of ppm at most (a few ms over minutes), so one confident
    window fixes the offset everywhere. Confidence is "high" when
      - the best window is unambiguous (ambiguity < 0.35, >= 10 beats),
      - >= 30 beats fall where the camera signal is healthy (covered_beats), and
        >= 85 % of those land within `tol_s` of a peak, and
      - the beat-interval pattern correlates best at this offset, not one beat
        either side (interval_correlation), with r > 0.5.
    """
    ev, pk = np.asarray(events_t, float), np.asarray(peaks_t, float)
    if len(ev) < 5 or len(pk) < 5:
        return None
    windows = []
    for s in np.arange(ev[0], max(ev[0] + 1e-9, ev[-1] - win_s + step_s), step_s):
        sel = ev[(ev >= s) & (ev < s + win_s)]
        fit = refine_offset(sel, pk, search_s=search_s) if len(sel) >= 10 else None
        if fit and fit["ambiguity"] is not None:
            windows.append({"start_t_s": round(float(s), 2), "n_beats": int(len(sel)), **fit})
    if not windows:
        return None
    best = min(windows, key=lambda w: (w["ambiguity"], w["jitter_ms"]))
    off, rr = best["offset_s"], best["beat_period_s"]
    res = beat_residuals(ev, pk, off)
    cov = covered_beats(ev, pk, off) & np.isfinite(res)
    res_c = res[cov] - np.median(res[cov]) if cov.any() else np.array([])  # constant arrival delay is not error
    frac = float(np.mean(np.abs(res_c) <= tol_s)) if len(res_c) else 0.0
    agree = [w for w in windows if abs(w["offset_s"] - off) < 0.4 * rr]
    shifts = {k: interval_correlation(ev, pk, off + k * rr)[0] for k in (-2, -1, 0, 1, 2)}
    r0, n_int = interval_correlation(ev, pk, off)
    others = [v for k, v in shifts.items() if k != 0 and v is not None]
    rr_ok = r0 is not None and r0 > 0.5 and all(r0 > v for v in others)
    high = (best["ambiguity"] < 0.35 and best["n_beats"] >= 10 and cov.sum() >= 30
            and frac >= 0.85 and rr_ok)
    return {"offset_s": off, "best_window": best,
            "confidence": "high" if high else "low",
            "n_beats": int(len(ev)), "n_beats_covered": int(cov.sum()),
            "frac_covered_within_tol": round(frac, 3), "tol_ms": tol_s * 1e3,
            "covered_residual_sd_ms": round(float(np.std(res_c)) * 1e3, 1) if len(res_c) else None,
            "interval_corr_by_beat_shift": {str(k): (round(v, 3) if v is not None else None)
                                            for k, v in shifts.items()},
            "n_intervals": n_int,
            "n_windows": len(windows), "n_windows_agreeing": len(agree)}


# ---------- session files ----------

def extract(session: Path, export: Path, margin_s: float = 120.0) -> dict:
    meta = json.loads((session / "meta.json").read_text())
    lo, hi = session_window(meta)
    hr, hrv = read_export(export, lo - margin_s, hi + margin_s)
    to_t = unix_to_session(meta)
    with open(session / "watch_hr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unix_time", "t_s", "bpm", "source"])
        for r in hr:
            w.writerow([f"{r['unix_time']:.3f}", f"{float(to_t(r['unix_time'])):.3f}", r["bpm"], r["source"]])
    n_beats = 0
    with open(session / "watch_beats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unix_time", "t_s", "inst_bpm", "hrv_record", "sdnn_ms"])
        for i, r in enumerate(hrv):
            for u, bpm in r["beats"]:
                w.writerow([f"{u:.3f}", f"{float(to_t(u)):.3f}", bpm, i, r["sdnn_ms"]])
                n_beats += 1
    return {"session_unix": [lo, hi], "n_hr_samples": len(hr), "n_hrv_records": len(hrv), "n_beats": n_beats,
            "sources": sorted({r["source"] for r in hr + hrv}),
            "hrv_records": [{"start_t_s": round(float(to_t(r["start"])), 2),
                             "end_t_s": round(float(to_t(r["end"])), 2),
                             "sdnn_ms": r["sdnn_ms"], "n_beats": len(r["beats"])} for r in hrv]}


def load_session_watch(session: Path):
    """watch_hr.csv / watch_beats.csv as arrays (t_s), or None if absent."""
    out = {}
    p = session / "watch_hr.csv"
    if p.exists():
        rows = list(csv.DictReader(open(p, newline="")))
        out["hr_t"] = np.array([float(r["t_s"]) for r in rows])
        out["hr_bpm"] = np.array([float(r["bpm"]) for r in rows])
    p = session / "watch_beats.csv"
    if p.exists():
        rows = list(csv.DictReader(open(p, newline="")))
        out["beat_t"] = np.array([float(r["t_s"]) for r in rows])
        out["beat_bpm"] = np.array([float(r["inst_bpm"]) for r in rows])
    return out or None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("export", type=Path, help="Apple Health export.zip, export.xml, or the unzipped folder")
    p.add_argument("--margin", type=float, default=120.0, help="seconds outside the session to keep")
    a = p.parse_args()
    info = extract(a.session, a.export, a.margin)
    print(json.dumps(info, indent=2))
    if not info["n_hr_samples"] and not info["n_hrv_records"]:
        print("No watch heart data in the session window. Check the export is newer than the session "
              "and that both clocks are right.")
    print(f"wrote {a.session / 'watch_hr.csv'} and watch_beats.csv")


if __name__ == "__main__":
    main()
