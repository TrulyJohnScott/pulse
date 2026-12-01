# ML experiments: plan

Four small experiments that share one dataset, one way of scoring, and one set of controls. Each one asks
something the hand-written pipeline already answers, so every model has a baseline to beat, and each one
ends as a page on the site.

## The lessons from the first try (Nov 28)

- "75 % within 5 bpm" came mostly from guessing the average: the heart rate only varied 2.2 bpm. → **Every dataset needs a
  wide range of heart rates, and every result reports error by heart-rate range.**
- Shifting the labels 37 s still left 61 %. → **A shifted-label control runs with every model.**
- Random windows leak between training and testing. → **Split by whole session, and by day where possible.**
- Beat-phase correlation was the one score that survived the controls (0.43, against −0.20 with the labels shifted). → **Keep phase-based metrics.**

## Shared dataset

**One recording session (about 6 min):**
- **Devices:** iPhone on the face running the Pulse app, laptop webcam with a fingertip running the Pulse app, and the Apple Watch running a Breathe session.
- **Blocks:**
  - rest, 2 min
  - exercise (stairs or squats), then sit and recover, 3 min
  - paced breathing to a metronome at 6/min, 1 min
- **Vary one thing per session:** window light, ceiling LED, dim, head motion, distance.

**Control sessions (about 1 min each), labelled "no pulse":** printed face photo, white sheet over the lens, camera pointed at the lamp, nothing in view.
The 2 existing "nothing in view" clips (26 s) count.

**Per frame, saved by the app** (the one app change needed): mean R, G, B of a 4×4 grid on the forehead and cheeks,
plus 2 background patches → **54 thin traces at 30 fps**. The app also saves the scene, its box, the capture time and its own beats.

**Labels, all derived after recording:**
| From | Gives |
|---|---|
| Finger (webcam) | beat times and waveform: dense, clean (0.8–1 % pulse) |
| Watch (Breathe) | beat times: independent; **used only for testing, never for training** |
| Metronome | the true breathing rate |
| Control sessions | "no pulse" |

**Alignment:** device clocks to start, then `lock_alignment` of watch to finger and finger to face beats (ms level).

**Target:** 10–12 sessions on at least 4 days (about 70 min), plus about 8 control minutes. Held out: 3 whole sessions, from a day the training never saw.

## Shared scoring

- `harmony()` against the **watch**: beats found, delay, jitter, rhythm r, HR error.
- Every number is reported by heart-rate range (< 75, 75–100, > 100 bpm) and by condition (light, motion).
- Controls on every model:
  1. labels shifted by more than 30 s, which must fall to chance;
  2. the no-pulse sessions, which must not produce a confident rate;
  3. the hand-written baseline;
  4. where it makes sense, an oracle ceiling (what the best possible answer would score).

---

## Experiment 1 · Denoise the face pulse (regression)

**Question:** can a tiny model pull a clean pulse out of the face traces, using the background patches to cancel light?

- **Input:** 10 s windows of the 54 traces (detrended, as % of level).
- **Target:** the finger's beat phase (cos φ, sin φ). It absorbs the constant forehead-to-finger delay and doesn't care about pulse shape.
- **Models, smallest first:**
  1. a ridge spatio-temporal filter (a few hundred weights);
  2. a mixing layer (54 → 4) plus a small temporal convolution (about 3–8k parameters);
  3. the same with the background patches removed, which measures what the light reference is worth.
- **Baselines:**
  - POS on one forehead box, then band-pass;
  - the Nov 28 GRU;
  - **oracle:** face traces averaged locked to the true beats, the most pulse there is to find.
- **Win condition:** beats found and rhythm r against the watch beat POS on held-out sessions, in every heart-rate range, with the shifted-label control at chance.
- **Bonus:** ~8k parameters fit in a JSON file, so the model can run live in the Pulse app (face mode).

## Experiment 2 · Is there a pulse? (classification)

**Question:** can a learned gate decide when to show a rate better than the hand-written one?

- **Input:** 5 s windows of the traces (face, finger or skin), the same windows the live app uses.
- **Labels:**
  - **pulse-good:** the classic estimate is within 5 bpm of the watch;
  - **pulse-bad:** there is a pulse, but the estimate is wrong (motion, light);
  - **no-pulse:** a control session.
- **Models:**
  1. logistic regression on about 10 hand features (autocorrelation, interval regularity, spectral peak share, clipping, background power);
  2. a tiny 1D CNN on the raw traces.
- **Baseline:** the app's current gate (regular intervals ±20 %, autocorrelation ≥ 0.5, 1 s hold).
- **Score:** error-against-coverage curves (shows a rate X % of the time with error Y), plus the false-rate share on no-pulse sessions.
- **Bonus:** feature weights say which check actually matters, and the winner can replace the gate in the app.

## Experiment 3 · Real-time beat detector (sequence labelling)

**Question:** can a small *causal* model place beats more accurately than "top 45 % of the window, 0.12 s late"?

- **Input:** the finger trace (and later the face trace), with only the past and up to 0.12 s of look-ahead, as the app allows.
- **Target:** per frame, the probability that a beat happened in this frame, from the **watch** beats.
  - This is the one experiment trained on watch beats. It then has to be judged against the finger peaks plus a held-out watch session, so it isn't scored by its own teacher.
- **Models:** a causal temporal convolution (dilated, about 2–5k parameters); peaks of the output become beats.
- **Baseline:** the live algorithm from `live.html`, with app defaults.
- **Score:** F1 within 50 ms, timing jitter, delay (look-ahead used), and behaviour on the problem events (lighting steps, motion).

## Experiment 4 · Breathing rate from the pulse (regression)

**Question:** from the pulse alone, how well can breathing rate be read, compared with the 3-signal fusion in the ladder (0.69 breaths/min)?

- **Input:** 30–60 s of finger or face beat intervals, pulse amplitude and baseline.
- **Labels:** the metronome rate (free and exact), plus breathing from the existing ladder for the unpaced stretches.
- **Models:** ridge regression on the three modulation spectra, then a small model.
- **Baseline:** the ladder's median of 3 finger signals (0.69/min on the 5-minute recording).
- **Note:** needs paced blocks at a few different rates (6, 10, 15/min) across sessions, or it will learn the average breathing rate.

---

## Order

| Step | What | Data needed | Why this order |
|---|---|---|---|
| 0 | App records the 54 traces; extractor + scoring harness; dry run on the 9 Nov 29 clips | existing | everything else plugs into it |
| 1 | **Exp 2, classification** | 2–3 sessions + controls | labels are the cheapest; it can use the existing controls |
| 2 | **Exp 3, beat detector** | 3–4 sessions | finger data is clean; directly improves the app |
| 3 | **Exp 4, breathing** | the paced blocks | labels are free from the metronome |
| 4 | **Exp 1, denoise** | all 10–12 sessions | needs the most data; it's the headline result |

Each experiment ends with a learning curve: score against minutes of training data. That curve is what says
whether more recording would help.

## Public versus private

- **Private (`experiments/ml/`):** videos, training code, raw labels.
- **Public (pulse-harmony):** one page per experiment with the result, the controls and the learning curve. The small models'
  weights as JSON, with the in-browser versions. Possibly the trace dataset itself (derived numbers only); decide once it exists.
