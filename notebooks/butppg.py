"""BUT PPG (PhysioNet, CC BY 4.0): load records and summarise the database.

    uv run --group notebook python notebooks/butppg.py            # summary

Smartphone PPG Database (BUT PPG) v2.0.0, Brno University of Technology: 10 s smartphone-camera PPG at 30 Hz
(fingertip or earlobe), ECG at 1 kHz with QRS annotations, a reference heart rate and a quality label per record.
Citation: Nemcova A. et al., "Brno University of Technology Smartphone PPG Database (BUT PPG)", PhysioNet (2024).
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "datasets" / "brno-university-of-technology-smartphone-ppg-database-but-ppg-2.0.0"


def _csv(name):
    with open(DB / name, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def table():
    """record id -> {subject, quality, hr, finger, motion, age, sex}"""
    q = {r["ID"]: r for r in _csv("quality-hr-ann.csv")}
    s = {r["ID"]: r for r in _csv("subject-info.csv")}
    out = {}
    for rid, r in q.items():
        info = s.get(rid, {})
        out[rid] = {"id": rid, "subject": rid[:3], "quality": int(r["Quality"]), "hr": float(r["HR"]) if r["HR"] else None,
                    "finger": info.get("Ear/finger") == "1", "motion": info.get("Motion", ""), "age": info.get("Age [years]"),
                    "sex": info.get("Gender")}
    return out


def load(rid: str):
    """(t, ppg, ECG R-peak times (s), table row). Subjects 132+ have the camera's red, green and blue means:
    ppg is then (n, 3) R, G, B as camera brightness. Subjects 100-111 have one stored signal: ppg is (n,)."""
    import wfdb
    p = wfdb.rdrecord(str(DB / rid / f"{rid}_PPG"))
    sig = np.asarray(p.p_signal, float)
    names = [n for n in (p.sig_name or []) if n]
    if sig.shape[1] == 3 and names == ["PPG_R", "PPG_G", "PPG_B"]:
        ppg = sig                                   # (n, 3)
    else:
        ppg = sig.ravel()                           # the original subjects: one value per stored "signal"
    t = np.arange(len(ppg)) / p.fs
    try:
        q = wfdb.rdann(str(DB / rid / rid), "qrs")
        r = np.asarray(q.sample, float) / (q.fs or 1000.0)   # the annotation file has no rate; the ECG is 1 kHz
    except FileNotFoundError:
        r = np.array([])
    return t, ppg, r, table()[rid]


def main():
    T = table()
    print(f"{len(T)} records, {len({r['subject'] for r in T.values()})} subjects")
    per = Counter(r["subject"] for r in T.values())
    print(f"records per subject: min {min(per.values())}, median {int(np.median(list(per.values())))}, max {max(per.values())}")
    fin = [r for r in T.values() if r["finger"]]
    print(f"fingertip records: {len(fin)} ({sum(r['quality'] for r in fin)} good), earlobe: {len(T) - len(fin)}")
    good_fin = [r for r in fin if r["quality"] == 1 and r["hr"]]
    hrs = np.array([r["hr"] for r in good_fin])
    print(f"good fingertip records: HR {hrs.min():.0f}-{hrs.max():.0f} bpm, <60: {np.sum(hrs < 60)}, >100: {np.sum(hrs > 100)}")
    print("motion codes (fingertip):", dict(Counter(r["motion"] for r in fin)))
    # per subject: how many good fingertip records, i.e. how long a chain could be
    chains = defaultdict(list)
    for r in good_fin:
        chains[r["subject"]].append(r["id"])
    lens = sorted((len(v) for v in chains.values()), reverse=True)
    print(f"subjects with good fingertip records: {len(chains)}; records each (top 10): {lens[:10]}; total {sum(lens)} = {sum(lens) * 10 / 60:.0f} min")
    # one record, to check the signal itself
    rid = good_fin[0]["id"]
    t, x, r, row = load(rid)
    print(f"example {rid}: ppg {len(x)} samples, range {x.min():.1f}..{x.max():.1f}, ECG beats {len(r)} "
          f"({60 * (len(r) - 1) / (r[-1] - r[0]):.0f} bpm from R-R; reference {row['hr']})")


if __name__ == "__main__":
    sys.exit(main())
