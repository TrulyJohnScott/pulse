# Pulse

Your pulse from a fingertip or your face, live in the browser: **https://pulse.shabilabs.fyi**

A personal, single-subject research prototype on consumer hardware. It is not a medical device and makes no clinical claims.

```
app/           the Pulse web app (React + Vite, static, everything runs in the visitor's browser)
experiments/   the capture and analysis scripts behind the numbers in the write-up
pulse_harmony/ the shared signal-processing helpers (band-pass, beat detection, MSPTD, beat matching)
notebooks/     later analyses: detector benchmarks, the BUT PPG benchmark, a Kalman heart-rate filter, replays
tests/         tests for the experiments
```


## The app

```powershell
cd app; npm install; npm run dev      # http://localhost:5173
npm run build                         # dist/, what Render serves (render.yaml)
```

- **Fingertip:** green in the centre of the frame, detrended against a 1 s moving average. A beat is assigned 0.12 s after its peak.
- **Face:** POS colour mixing and autocorrelation, on a forehead box placed from MediaPipe BlazeFace eye points.
- **The gate:** a rate is shown only while the pulse is regular and repeats itself.
- **Recording:** the video and per-frame and per-beat CSVs are handed to the visitor to save. Nothing is uploaded.

## The experiments

Run from the repo root with `uv run python experiments/<script>.py`. The scripts need recordings in `sessions/` and `data/`, which stay on this computer (git-ignored).

| Script | What it produced |
|---|---|
| `record.py` | lossless webcam video, microphone audio and clock pairs, with a coded sync beep |
| `sync.py` | puts other devices on the laptop's clock using the beep (t = a·t_device + b) |
| `watch.py` | Apple Watch beat times from a Health export, locked onto the camera beats |
| `vitals.py` | heart rate, HRV and breathing rate from the finger, checked against the watch |
| `ladder.py` | the ladders of sophistication: finger beats 42 % → 96 % real and HR error 55 → 1.1 bpm; also the breathing and face ladders |
| `noise_model.py` | why the face fails on the webcam: a pulse of about 0.04 % of the light against about 0.14 % noise |
| `pulse_ml.py` | the small-model experiment and its anti-cheat controls |

`common.py` holds the few helpers these share.

```powershell
uv sync
uv run pytest
```

## Licences and third-party pieces

- Code in this repository: MIT (see `LICENSE`).
- `pulse_harmony/msptd.py`: a port of the MSPTD detector from the PPG-beats toolbox (P. H. Charlton, MIT).
- `app/public/assets/mediapipe/blaze_face_short_range.tflite`: Google MediaPipe BlazeFace model, Apache 2.0.
- The beat benchmarks can also score `qppg` (a port of the PhysioNet Cardiovascular Signal Toolbox detector).
  It is GPL, so it is not included here; those rows are skipped when it is absent.
