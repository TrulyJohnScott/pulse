import csv
import json
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from watch import extract, parse_beat_time, read_export, refine_offset  # noqa: E402

TZ = timezone(timedelta(hours=-8))
FMT = "%Y-%m-%d %H:%M:%S %z"


def d(dt):
    return dt.strftime(FMT)


def clock12(dt):
    """Apple's style: '11:01:02.54 PM' (narrow no-break space before AM/PM)."""
    h = dt.hour % 12 or 12
    return f"{h}:{dt:%M:%S}.{dt.microsecond // 10000:02d} {'PM' if dt.hour >= 12 else 'AM'}"


def make_export(path, hr, hrv):
    """hr: [(datetime, bpm)], hrv: [(start, end, sdnn, [beat datetimes], [bpm])]."""
    rec = []
    for t, bpm in hr:
        rec.append(f'<Record type="HKQuantityTypeIdentifierHeartRate" sourceName="Test Watch" unit="count/min" '
                   f'startDate="{d(t)}" endDate="{d(t)}" value="{bpm}"/>')
    for s, e, sdnn, beats, bpms in hrv:
        inner = "".join(f'<InstantaneousBeatsPerMinute bpm="{b}" time="{clock12(t)}"/>' for t, b in zip(beats, bpms))
        rec.append(f'<Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN" sourceName="Test Watch" '
                   f'unit="ms" startDate="{d(s)}" endDate="{d(e)}" value="{sdnn}">'
                   f'<HeartRateVariabilityMetadataList>{inner}</HeartRateVariabilityMetadataList></Record>')
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<!DOCTYPE HealthData [\n<!ELEMENT HealthData (ExportDate,Record*)>\n'
           '<!ATTLIST HealthData locale CDATA #REQUIRED>\n]>\n'
           '<HealthData locale="en_US"><ExportDate value="x"/>' + "".join(rec) + "</HealthData>")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("apple_health_export/export.xml", xml)


def beats_with_hrv(t0, n, seed=0):
    """Beat times with breathing-like rate variation (so alignment is unambiguous)."""
    rng = np.random.default_rng(seed)
    rr = 0.9 + 0.08 * np.sin(2 * np.pi * np.arange(n) / 6.5) + 0.01 * rng.standard_normal(n)
    return t0 + np.cumsum(rr)


def test_parse_beat_time_formats_and_midnight():
    anchor = datetime(2026, 11, 27, 23, 59, 50, tzinfo=TZ)
    assert parse_beat_time("11:59:55.25 PM", anchor) == anchor + timedelta(seconds=5.25)
    assert parse_beat_time("23:59:55.25", anchor) == anchor + timedelta(seconds=5.25)
    assert parse_beat_time("12:00:01.50 AM", anchor) == anchor + timedelta(seconds=11.5)


def test_read_export_window_and_beats(tmp_path):
    t0 = datetime(2026, 11, 27, 23, 0, 0, tzinfo=TZ)
    beats = [t0 + timedelta(seconds=10 + 0.87 * i) for i in range(20)]
    make_export(tmp_path / "export.zip",
                hr=[(t0 - timedelta(hours=2), 70), (t0 + timedelta(seconds=5), 66), (t0 + timedelta(seconds=10), 67)],
                hrv=[(beats[0], beats[-1], 41.5, beats, [69] * 20)])
    hr, hrv = read_export(tmp_path / "export.zip", t0.timestamp(), t0.timestamp() + 60)
    assert [r["bpm"] for r in hr] == [66, 67]
    assert len(hrv) == 1 and hrv[0]["sdnn_ms"] == 41.5
    got = np.array([u for u, _ in hrv[0]["beats"]])
    want = np.array([b.timestamp() for b in beats])
    assert np.max(np.abs(got - want)) < 0.006  # centisecond resolution


def test_refine_offset_recovers_shift():
    peaks = beats_with_hrv(100.0, 60)
    watch_beats = peaks - 0.73 + 0.005 * np.random.default_rng(1).standard_normal(peaks.size)
    fit = refine_offset(watch_beats[5:50], peaks)
    assert abs(fit["offset_s"] - 0.73) < 0.01
    assert fit["ambiguity"] < 0.5


def test_refine_offset_flags_periodic_ambiguity():
    peaks = 100 + 0.9 * np.arange(60)
    fit = refine_offset(peaks[5:50] - 0.3, peaks)
    assert fit["ambiguity"] > 0.8


def test_extract_writes_session_times(tmp_path):
    unix_t0 = datetime(2026, 11, 27, 23, 0, 0, tzinfo=TZ).timestamp() + 0.4
    sess = tmp_path / "s"
    sess.mkdir()
    (sess / "meta.json").write_text(json.dumps({"clock_pairs": [
        {"label": "start", "t_s": 0.0, "unix_time": unix_t0},
        {"label": "stop", "t_s": 120.0, "unix_time": unix_t0 + 120.0}]}))
    bt = beats_with_hrv(unix_t0 + 30, 70)
    beats = [datetime.fromtimestamp(round(u, 2), tz=TZ) for u in bt]
    make_export(tmp_path / "export.zip", hr=[(beats[3].replace(microsecond=0), 64)],
                hrv=[(beats[0].replace(microsecond=0), beats[-1].replace(microsecond=0), 50.0, beats, [66] * 70)])
    info = extract(sess, tmp_path / "export.zip")
    assert info["n_beats"] == 70 and info["n_hr_samples"] == 1
    rows = list(csv.DictReader(open(sess / "watch_beats.csv", newline="")))
    t_s = np.array([float(r["t_s"]) for r in rows])
    assert np.max(np.abs(t_s - (bt - unix_t0))) < 0.01


def test_lock_alignment_finds_one_clear_stretch():
    from watch import lock_alignment
    rng = np.random.default_rng(3)
    # steady rate for most of the recording, one stretch of paced-breathing variation
    rr = np.full(130, 0.9)
    rr[60:85] += 0.1 * np.sin(2 * np.pi * np.arange(25) / 6)
    peaks = 10 + np.cumsum(rr + 0.002 * rng.standard_normal(rr.size))
    watch_beats = peaks[40:100] - 1.27 + 0.004 * rng.standard_normal(60)
    res = lock_alignment(watch_beats, peaks)
    assert res["confidence"] == "high"
    assert abs(res["offset_s"] - 1.27) < 0.01
    assert res["frac_covered_within_tol"] > 0.95


def test_lock_alignment_ignores_reference_dropout():
    """Camera peaks missing for the last third: those watch beats can't be matched,
    but the alignment where the camera works is still high confidence."""
    from watch import lock_alignment
    rng = np.random.default_rng(7)
    rr = 0.65 + 0.06 * np.sin(2 * np.pi * np.arange(400) / 9) + 0.01 * rng.standard_normal(400)
    truth = 5 + np.cumsum(rr)
    peaks = truth[truth < 180]
    peaks = np.r_[peaks, truth[(truth >= 180)][::4]]  # dropout: only every 4th beat found
    watch_beats = truth[20:300] - 0.49 + 0.01 * rng.standard_normal(280)
    res = lock_alignment(watch_beats, peaks)
    assert res["confidence"] == "high", res
    assert abs(res["offset_s"] - 0.49) < 0.02
    assert res["n_beats_covered"] < res["n_beats"]


def test_lock_alignment_low_when_rate_is_perfectly_steady():
    """No rate variation: offsets one beat apart fit equally well, so not confident."""
    from watch import lock_alignment
    peaks = 5 + 0.65 * np.arange(300)
    res = lock_alignment(peaks[20:200] - 0.3, peaks)
    assert res is None or res["confidence"] == "low"


def test_interval_correlation_separates_one_beat_shifts_despite_skips():
    from watch import interval_correlation
    rng = np.random.default_rng(11)
    rr = 0.63 + 0.03 * np.sin(2 * np.pi * np.arange(300) / 9) + 0.015 * rng.standard_normal(300)
    peaks = 5 + np.cumsum(rr)
    keep = rng.random(300) > 0.1  # watch skips ~10 % of beats
    watch_beats = peaks[keep] - 0.5
    r = {k: interval_correlation(watch_beats, peaks, 0.5 + k * 0.63)[0] for k in (-1, 0, 1)}
    assert r[0] > 0.8
    assert r[0] - max(r[-1], r[1]) > 0.15
