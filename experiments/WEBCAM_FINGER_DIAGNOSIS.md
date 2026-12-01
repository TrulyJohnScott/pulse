# Why the live app rarely showed a rate on the webcam fingertip (2026-11-29 recordings)

Recordings: data/pulse/pulse-2026-11-30-05-53-12 (rest, Breathe), -06-02-58 (recovery 1), -06-10-28 (recovery 2),
Samsung laptop webcam, "Prep for finger" locked (manual exposure 31.25 ms, manual white balance, green ≈ 10).
Live app: rate shown 1 % (rest) and about 26 % (recovery 1) of the time. The iPhone face, recorded at the same time, showed a rate 85 % of the time.

## Not the camera

- **Clean minutes:** frame-to-frame noise in the box mean is 0.16 % (sum of colours), with no lighting steps at all.
- **Spectrum:** the pulse (1.45–1.63 Hz) is the strongest component; no flicker alias peaks.
- **Heart rate:** the spectral rate per 30 s matches the Apple Watch within a few bpm in almost every block.
- **Channel:** green is the right one: its pulse is 0.72 % of the level against 0.29 % for red, with the same spectral quality.

## The cause: finger shifts, and how the live algorithm handles them

- **Placement transients:** the lighting steps (54 and 107) and scene flips happen almost only while the finger is placed or taken off (start and end, green up to about 140), plus one lift mid-recording.
- **Finger shifts:** in the clean minutes the finger shifts about **5 times per minute** (green changing more than 8 % within 1 s, both colours together: pressure or position). Example: 154.4 s in the rest recording (notebooks/out/webcam_finger_rest_150s.png).
- **What a shift does to the algorithm:**
  1. The 1 s moving average cannot follow a ~20 % change over ~1 s, so the "pulse" shows a fake swing of about 7 %, against real beats of about 1.5 %.
  2. The trigger is 55 % of the last 5 s range, so that swing sets the scale for 5 s. The real beats, often weaker after the pressure change, are missed or small bumps are counted instead.
  3. The lighting-step guard only reacts to a jump of more than 3 % within one frame, and a shift spread over about 30 frames never trips it.
- **Effect on the gate:** the beat intervals become erratic, and the gate's "every interval within 20 % of the 6 s median" check fails. It failed on 97 % (rest) and 71 % (recovery) of windows for the live beats, against 4 % and 0 % for the watch's own beats (skipped beats filled in). So the heart was regular enough; the detection was not.
- **After a shift:** a rate was shown 0–7 % of the time in the 6 s that followed.
- **Rest is worse than recovery even away from shifts:** smaller shifts and the deep, slow Breathe breathing (heart rate 70–111 bpm at rest) also dominate the 5 s window.

## The offline detectors on the same green, clean minutes, rest

- **Offline baseline:** found 91 %, real 85 %.
- **Live algorithm:** found 79 %, real 76 %.
- **Caveat:** the watch alignment for this recording is low confidence.

## Fixes to test offline, with the replay harness (notebooks/replay.py) scoring each against the watch

1. **Trigger:** use a robust spread, e.g. the 10th–90th percentile of the window instead of min–max, so one swing cannot set the scale.
2. **Slow shifts:** detect them as segment breaks (for example more than 6 % within 0.5 s), or remove the trend with a median filter / band-pass instead of a 1 s mean.
3. **Regularity:** compare each interval with its neighbours, not the 6 s median. This also fixes the breathing-rhythm failure seen on the IMG_6530 clip.
4. **Physical:** rest the hand on the table with steady, light pressure (a simple stand for the finger).
