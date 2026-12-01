"""Heart-rate scenarios from BUT PPG records of different people, chained by rate.

    uv run --group notebook python notebooks/butppg_ramps.py

  ramp:  good fingertip records ordered so the heart rate climbs in small steps (at most 4 bpm per piece) from
         the slowest available to the fastest, then back down with records not yet used: exercise and recovery
  slow:  every good fingertip record under 60 bpm, slowest first: the slow-heart case
Each uses the same splice as butppg_chains.py (beat feet, interval match, level and size faded, 0.1 s blend) and
the per-record ECG offset, so the truth is each piece's own ECG beats. Different people means the pulse shape and
noise change at the joins too: a stress test for tracking a changing rate, not one person's physiology.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import butppg as B  # noqa: E402
from butppg_chains import OUT, evaluate, splice_chain  # noqa: E402


def candidates():
    T = B.table()
    return sorted([r for r in T.values() if r["finger"] and r["quality"] == 1 and int(r["subject"]) >= 132 and r["hr"]],
                  key=lambda r: r["hr"])


def ramp_ids(recs, step=4.0):
    up, used = [], set()
    hr = recs[0]["hr"]
    while True:                                    # climb: the next record within (hr, hr + step], slowest first
        nxt = [r for r in recs if r["id"] not in used and hr < r["hr"] <= hr + step]
        if not nxt:
            break
        r = nxt[0]; up.append(r["id"]); used.add(r["id"]); hr = r["hr"]
    down = []
    while True:                                    # descend with unused records: [hr - step, hr)
        nxt = [r for r in reversed(recs) if r["id"] not in used and hr - step <= r["hr"] < hr]
        if not nxt:
            break
        r = nxt[0]; down.append(r["id"]); used.add(r["id"]); hr = r["hr"]
    return up + down


def main():
    recs = candidates()
    hr_of = {r["id"]: r["hr"] for r in recs}
    scenarios = {"ramp": ramp_ids(recs), "slow": [r["id"] for r in recs if r["hr"] < 60]}
    for name, ids in scenarios.items():
        path = OUT / f"scenario-{name}.json"
        chain = splice_chain(ids)
        path.write_text(json.dumps(chain))
        hrs = [hr_of[i] for i in ids]
        print(f"{name}: {len(chain['pieces'])} pieces, {chain['t'][-1] / 60:.1f} min, heart rate {hrs[0]:.0f} -> {max(hrs):.0f} -> {hrs[-1]:.0f} bpm"
              f" ({len({i[:3] for i in ids})} people)", flush=True)
        for label, kw in (("as recorded", {}), ("red held", {"red_override": 200.0})):
            r = evaluate(chain, **kw)
            print(f"   {label:12s} rate shown {r['shown']:4.0%} | rate error {r['rate_err']:.1f} bpm | beats F1 {r['f1']:.2f} "
                  f"(found {r['found']:.0%}, real {r['real']:.0%})", flush=True)


if __name__ == "__main__":
    main()
