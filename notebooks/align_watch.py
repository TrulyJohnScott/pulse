"""Put the Apple Watch's Breathe beats on each Pulse recording's clock.

    uv run --group notebook python notebooks/align_watch.py data/pulse/watch_2026-11-30.json data/pulse/<prefix> [...]

1. Coarse: every recording's session.json has its wall-clock start, and the watch's beats are wall-clock times;
   both clocks are set from the network, so recording time = watch unix time - start.
2. Fine: lock_alignment slides the watch beats until they lock onto the recording's own beats (beat rhythm makes
   the true offset unique; the result says how confident). Recording beats: MSPTD on the recording's own
   per-frame green (6 s windows, no global threshold, so finger-placement transients don't hide the beats).
   The device clocks are network-synced, so only offsets within +-1.5 s of the wall clock are searched.
Writes <prefix>-watch.json (beat times on the recording clock) next to each recording, and prints the offsets.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "experiments"))
from replay import load_recording  # noqa: E402
from rerun_clip import M, ph  # noqa: E402
import watch  # noqa: E402


def main():
    w = json.loads(Path(sys.argv[1]).read_text())
    beats_unix = np.array(sorted(b[0] for r in w["hrv"] for b in r["beats"]))
    for prefix in sys.argv[2:]:
        d = load_recording(Path(prefix))
        start = datetime.fromisoformat(d["started"].replace("Z", "+00:00")).timestamp()
        coarse = beats_unix - start
        t = d["t"]
        sel = coarse[(coarse > t[0] - 5) & (coarse < t[-1] + 5)]
        tu = np.arange(t[0], t[-1], 1 / 30.0)
        x = ph.bandpass(np.interp(tu, t, -d["rgb"][:, 1]), 30.0, 0.5, 8.0)
        pk, _ = M.msptd(x, 30.0)
        own = tu[pk]
        lk = watch.lock_alignment(sel, own, search_s=1.5)
        if lk and abs(lk["offset_s"]) > 1.5:          # a lock outside the clocks' agreement is a wrong lock
            lk = None
        off = lk["offset_s"] if lk else 0.0
        conf = lk["confidence"] if lk else "none"
        fine = sel + off
        Path(f"{prefix}-watch.json").write_text(json.dumps([round(float(v), 4) for v in fine]))
        m = ph.match_beats(fine, own, tol_s=0.15)
        extra = f" rhythm r by beat shift {lk['interval_corr_by_beat_shift']}" if lk else ""
        print(f"{Path(prefix).name}: {d['camera']}, {len(sel)} watch beats in span; clock offset {off * 1000:+.0f} ms ({conf});"
              f" own beats matched {m['sensitivity']:.0%}.{extra}")


if __name__ == "__main__":
    main()
