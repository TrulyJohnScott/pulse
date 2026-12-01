"""Pure webcam + mic recorder: no pulse processing, just lossless video, audio and clocks.

    uv run python record.py --label finger_iphoneface

Keys
  k      lock exposure / gain / white balance / focus at their current auto values
         (do this once the finger or face is in place and the image has settled)
  u      unlock (back to auto)
  s      driver camera settings dialog (DirectShow)
  [ / ]  exposure one step darker / brighter (after locking)
  space  start recording; it runs until you press space again (or q)
  q/Esc  quit (stops a recording first)

A coded sync beep plays at start and stop so an iPhone recording can be aligned with
`uv run python sync.py align <session> IMG_xxxx.MOV --name iphone`. Tsks heard by both mics
refine that alignment.

Writes sessions/<stamp>_rec_<label>/:
  video.mkv          lossless FFV1; frame n = row n of frames.csv
  frames.csv         frame, t_s, full-frame mean b/g/r, centre-box mean b/g/r, saturated fraction
  audio.wav, audio_blocks.csv   laptop mic and its sample-to-clock map
  sync_beeps.csv     beep request times
  meta.json          clock pairs (t_s <-> unix time), camera lock report, frame and drop counts
The preview shows the centre-box red trace so you can see the finger pulse before recording;
nothing from it affects what is saved.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import ThreadedWriter, lock_processing, open_camera, read_props, set_auto
from sync import SYNC_PATTERN, SyncBeeper, clock_pair

WINDOW = "record  (k lock, space rec start/stop, q quit)"


def centre_box(h: int, w: int, frac: float = 0.4) -> tuple[int, int, int, int]:
    bw, bh = int(w * frac), int(h * frac)
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return x0, y0, x0 + bw, y0 + bh


class Recording:
    def __init__(self, root: Path, label: str, meta: dict, frame_size: tuple[int, int], fps: float):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = root / f"{stamp}_rec{'_' + label if label else ''}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.perf_counter()
        self.clock_pairs = [self._pair("start")]
        self.frames_f = open(self.dir / "frames.csv", "w", newline="")
        self.frames = csv.writer(self.frames_f)
        self.frames.writerow(["frame", "t_s", "full_b", "full_g", "full_r",
                              "box_b", "box_g", "box_r", "saturated_frac"])
        self.beeps_f = open(self.dir / "sync_beeps.csv", "w", newline="")
        self.beeps = csv.writer(self.beeps_f)
        self.beeps.writerow(["label", "t_s"])
        self.n = 0
        w, h = frame_size
        vw = cv2.VideoWriter(str(self.dir / "video.mkv"), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
        if not vw.isOpened():
            raise SystemExit("FFV1 video writer unavailable")
        self.video = ThreadedWriter(vw)
        self.meta = {**meta, "label": label, "started_local": datetime.now().isoformat(timespec="seconds"),
                     "time_base": "t_s = seconds since recording start (time.perf_counter)",
                     "unix_time_at_t0": self.clock_pairs[0]["unix_time"] - self.clock_pairs[0]["t_s"]}

    def _pair(self, label: str) -> dict:
        cp = clock_pair()
        return {"label": label, "t_s": cp["perf_counter"] - self.t0, "unix_time": cp["unix_time"],
                "read_uncertainty_s": cp["read_uncertainty_s"]}

    def frame(self, t: float, img: np.ndarray, box) -> None:
        x0, y0, x1, y1 = box
        full = img.reshape(-1, 3).mean(0)
        roi = img[y0:y1, x0:x1]
        bm = roi.reshape(-1, 3).mean(0)
        sat = float((roi >= 250).any(axis=2).mean())
        self.frames.writerow([self.n, f"{t - self.t0:.6f}", *(f"{v:.4f}" for v in full),
                              *(f"{v:.4f}" for v in bm), f"{sat:.5f}"])
        self.video.write(img)
        self.n += 1

    def beep(self, t: float, label: str) -> None:
        self.beeps.writerow([label, f"{t - self.t0:.6f}"])
        self.beeps_f.flush()

    def close(self, extra: dict) -> None:
        dur = time.perf_counter() - self.t0
        self.clock_pairs.append(self._pair("stop"))
        self.video.release()
        self.meta.update(extra, clock_pairs=self.clock_pairs, duration_s=round(dur, 3), n_frames=self.n,
                         video_frames_written=self.video.written, video_frames_dropped=self.video.dropped,
                         mean_fps=round(self.n / dur, 3) if dur else None)
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        self.frames_f.close()
        self.beeps_f.close()
        print(f"Saved {self.n} frames ({dur:.1f} s, {self.video.dropped} dropped) -> {self.dir}")


def draw_trace(img: np.ndarray, vals, y0: int, hgt: int) -> None:
    if len(vals) < 30:  # np.convolve(mode="same") returns the kernel's length when the input is shorter
        return
    v = np.asarray(vals, float)
    v = v - np.convolve(v, np.ones(15) / 15, mode="same")  # crude detrend for the preview only
    v = v[7:-7]
    if v.size < 2 or not np.ptp(v):
        return
    w = img.shape[1]
    xs = np.linspace(0, w - 1, v.size).astype(int)
    ys = (y0 + hgt / 2 - (v - v.mean()) / (np.ptp(v) + 1e-9) * hgt * 0.9).astype(int)
    cv2.polylines(img, [np.column_stack([xs, ys]).astype(np.int32)], False, (80, 80, 255), 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--label", default="")
    p.add_argument("--out", default="sessions")
    p.add_argument("--no-audio", action="store_true", help="do not record the laptop mic")
    p.add_argument("--no-beep", action="store_true", help="do not play the sync beep at start/stop")
    args = p.parse_args()

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    set_auto(cap)
    audio = None
    if not args.no_audio:
        try:
            from audio_ref import AudioInput
            audio = AudioInput()
            print(f"Mic: {audio.device}")
        except Exception as exc:  # noqa: BLE001
            print(f"Audio disabled ({exc})")
    beeper = None
    if not args.no_beep:
        try:
            beeper = SyncBeeper()
            print(f"Sync beep output: {beeper.device}")
        except Exception as exc:  # noqa: BLE001
            print(f"Beep disabled ({exc})")

    locked: dict | None = None
    rec: Recording | None = None
    stop_at: float | None = None
    trace: deque = deque(maxlen=240)
    fps_t: deque = deque(maxlen=60)
    cv2.namedWindow(WINDOW)

    def finish() -> None:
        nonlocal rec, stop_at
        extra = audio.stop_recording() if audio else {}
        rec.close(extra)
        rec, stop_at = None, None

    while True:
        ok, frame = cap.read()
        now = time.perf_counter()
        if not ok:
            print("Camera read failed")
            break
        fps_t.append(now)
        box = centre_box(*frame.shape[:2])
        if rec:
            rec.frame(now, frame, box)
        if audio:
            audio.drain()  # writes audio.wav while recording; chirp detection is ignored here
        if stop_at is not None and now >= stop_at:
            finish()

        x0, y0, x1, y1 = box
        trace.append(float(frame[y0:y1, x0:x1, 2].mean()))
        view = frame.copy()
        cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 255), 1)
        draw_trace(view, trace, view.shape[0] - 90, 80)
        fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 and fps_t[-1] > fps_t[0] else 0
        m = frame[y0:y1, x0:x1].reshape(-1, 3).mean(0)
        status = (f"{'LOCKED' if locked else 'AUTO'}  exp {cap.get(cv2.CAP_PROP_EXPOSURE):+.0f}  {fps:4.1f} fps  "
                  f"box R {m[2]:5.1f} G {m[1]:5.1f} B {m[0]:5.1f}")
        cv2.putText(view, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if rec:
            msg = f"REC {now - rec.t0:6.1f} s" + ("  stopping..." if stop_at else "")
            cv2.putText(view, msg, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if rec.video.dropped:
                cv2.putText(view, f"dropped {rec.video.dropped}", (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255), 1)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("k"):
            locked = lock_processing(cap)
            print("Locked:", {k: v["read_back"] for k, v in locked["requests"].items()})
        elif key == ord("u"):
            set_auto(cap)
            locked = None
            print("Camera back on auto")
        elif key == ord("s"):
            cap.set(cv2.CAP_PROP_SETTINGS, 1)
        elif key in (ord("["), ord("]")) and locked:
            exp = cap.get(cv2.CAP_PROP_EXPOSURE) + (-1 if key == ord("[") else 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, exp)
            print(f"Exposure -> {cap.get(cv2.CAP_PROP_EXPOSURE)}")
        elif key == ord(" "):
            if rec is None:
                if not locked:
                    print("Warning: recording with camera on AUTO (press k first to lock)")
                meta = {"camera_index": args.camera, "locked": bool(locked), "lock_report": locked,
                        "camera_at_start": read_props(cap), "centre_box_xyxy": list(box),
                        "sync_pattern": SYNC_PATTERN if beeper else None}
                rec = Recording(Path(args.out), args.label, meta, (frame.shape[1], frame.shape[0]), args.fps)
                if audio:
                    audio.start_recording(rec.dir, rec.t0)
                if beeper:
                    rec.beep(beeper.play(), "start")
                print(f"Recording -> {rec.dir}  (space to stop)")
            elif stop_at is None:
                if beeper:
                    rec.beep(beeper.play(), "stop")
                    stop_at = time.perf_counter() + beeper.duration + 0.8  # let both mics hear it
                else:
                    finish()

    if rec:
        if beeper and stop_at is None:
            rec.beep(beeper.play(), "stop")
            end = time.perf_counter() + beeper.duration + 0.8
            while time.perf_counter() < end:
                ok, frame = cap.read()
                if ok:
                    rec.frame(time.perf_counter(), frame, centre_box(*frame.shape[:2]))
                if audio:
                    audio.drain()
        finish()
    if audio:
        audio.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
