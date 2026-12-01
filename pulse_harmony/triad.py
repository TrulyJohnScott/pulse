"""The triad file: one recording, three sensors, one clock.

A triad JSON holds only derived numbers, never video or images:

    {
      "format": "pulse-harmony/triad@1",
      "title": "...", "date": "YYYY-MM-DD", "synthetic": false, "note": "...",
      "sections": [{"name": "still", "t0": 8, "t1": 30}],
      "sources": {
        "watch":  {"label": "Apple Watch", "site": "wrist", "kind": "beats", "beats": [t, ...]},
        "finger": {"label": "...", "site": "fingertip", "kind": "camera", "fs": 30, "t0": 0.0,
                   "r": [...], "g": [...], "b": [...], "method": "red",
                   "bandpass": [0.7, 3.5], "align": {"a": 1, "b": 0, "how": "..."}},
        "face":   {... "method": "pos"}
      }
    }

Camera sources carry the mean red, green and blue inside the skin crop for every sample,
already on an even grid (fs) and already on the shared clock (t = t0 + i / fs). Everything
after that, from colour to beats, is computed by `process_source` here and by the
TypeScript port in the browser.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .beats import detect_beats
from .signal import bandpass, pulse_signal

FORMAT = "pulse-harmony/triad@1"


def load(path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    return d


def save(d: dict, path) -> None:
    d = {"format": FORMAT, **{k: v for k, v in d.items() if k != "format"}}
    Path(path).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")


def process_source(src: dict) -> dict:
    """One source -> {"beats", and for cameras "t", "pulse", "fs"} ready for harmony()."""
    if src.get("kind", "camera") == "beats":
        return {"beats": np.asarray(src["beats"], float)}
    fs = float(src["fs"])
    rgb = np.column_stack([src["r"], src["g"], src["b"]]).astype(float)
    t = float(src.get("t0", 0.0)) + np.arange(len(rgb)) / fs
    lo, hi = src.get("bandpass", [0.7, 3.5])
    x = bandpass(pulse_signal(rgb, fs, src.get("method", "green")), fs, lo, hi)
    return {"t": t, "pulse": x, "fs": fs, "beats": detect_beats(t, x, fs)}


def process(triad: dict) -> dict:
    return {name: process_source(s) for name, s in triad["sources"].items()}
