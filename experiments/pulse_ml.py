"""How much synced finger + webcam data would a small learned model need? Tested on the
webcam recordings we already have.

    uv run --group ml python pulse_ml.py [--quick]

Inputs to every model: 6 webcam channels at 30 Hz (box R, G, B and whole-frame R, G, B),
as % brightness change, band-passed 0.5-4 Hz, each 10 s window standardized.
Target: the beat phase as (cos phi, sin phi), phi = 0 at each beat. Predicting phase rather
than the finger waveform keeps the target clean and absorbs any fixed face-to-finger delay.
Score: HR from the FFT of the predicted cos(phi) per 10 s test window, within 5 bpm of the
true HR; and correlation of predicted with true cos(phi).

Models
  fft      no learning: box green, band-pass, FFT peak (the baseline)
  linear   learned spatio-temporal filter: ridge regression from all 6 channels x 31 lags
           (+-0.5 s) to the target. A few hundred numbers.
  gru      small bidirectional GRU (hidden 24) + linear head, ~6k parameters

Experiment A, real: the 5-minute session with the iPhone finger beats as truth. 5 time blocks;
  train on 4, test on the held-out block (cross-validation by time, never random windows).
Experiment B, learning curve: pulses of known size injected into the REAL webcam noise of all
  five recordings (~9 min). Pulse: the finger's beat waveform, random HR 55-120 with drift,
  skin-like channel weights (G 1, B 0.5, R 0.33; whole frame diluted 5-10x). Test noise is a
  held-out recording plus the last minute of the 5-minute one, never seen in training. Train on
  0.5-7 minutes of noise, at three pulse sizes, to see where learning beats the baseline and
  how the accuracy grows with minutes.

Writes ml/learning_curve.json and ml/learning_curve.png in the repo root.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common as fl
import common as ft
import noise_model as nm

FS = 30.0
WIN = 300  # 10 s
SESSIONS = ["20261127-230901_face_test", "20261128-002337_face_breath-test", "20261128-002503_face_breath-test",
            "20261128-002807_face_breath-test", "20261128-003542_face_breath-test"]
MAIN = "20261128-002807_face_breath-test"
TEST_SESSION = "20261128-003542_face_breath-test"
CH = ["box R", "box G", "box B", "frame R", "frame G", "frame B"]


def channels(session: Path) -> tuple[np.ndarray, np.ndarray]:
    d = fl.load(session)
    X = np.column_stack([nm.rel(d["roi"][:, i]) for i in range(3)] + [nm.rel(d["full"][:, i]) for i in range(3)])
    return d["t"], nm.band(X, 0.5, 4.0)


def finger_shape(root: Path) -> np.ndarray:
    """Harmonic coefficients of the finger beat, unit peak-to-peak (used for injected pulses)."""
    s = root / "sessions" / MAIN
    d = fl.load(s)
    beats, _ = ft.load_reference(s)
    ref = ft.Reference(beats)
    m = (d["t"] >= 60) & (d["t"] <= 220)
    coef, *_ = nm.fit_pulse(nm.rel(d["finger_level"][m])[:, None], ref.phase(d["t"][m]))
    return coef[:, 0] / nm.ptp_model(coef)[0]


def synth_phase(n: int, rng) -> np.ndarray:
    hr = rng.uniform(55, 120)
    drift = np.cumsum(rng.normal(0, 0.15, n))  # bpm random walk
    drift -= np.linspace(0, drift[-1], n) * 0.5
    bpm = np.clip(hr + drift, 45, 150)
    return 2 * np.pi * np.cumsum(bpm / 60) / FS + rng.uniform(0, 2 * np.pi)


def inject(noise: np.ndarray, amp: float, shape: np.ndarray, rng):
    """noise (n, 6) in %; returns x (n, 6) and phi (n,)."""
    phi = synth_phase(len(noise), rng)
    wave = nm.design(phi) @ shape  # unit p-p, + = more blood
    dil = rng.uniform(0.1, 0.2)
    w = np.array([0.33, 1.0, 0.5, 0.33 * dil, dil, 0.5 * dil]) * rng.uniform(0.8, 1.2, 6)
    return noise - amp * wave[:, None] * w[None], phi  # more blood = darker


def windows(x: np.ndarray, hop: int):
    return [slice(i, i + WIN) for i in range(0, len(x) - WIN + 1, hop)]


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def hr_of(sig: np.ndarray) -> float:
    return fl.m_fft(sig - sig.mean())


def true_hr(phi: np.ndarray) -> float:
    return 60 * (phi[-1] - phi[0]) / (2 * np.pi * (len(phi) - 1) / FS)


# ---------------------------------------------------------------- models

LAGS = 15


def lag_features(x: np.ndarray) -> np.ndarray:
    n, c = x.shape
    out = np.zeros((n, c * (2 * LAGS + 1)))
    for j, lag in enumerate(range(-LAGS, LAGS + 1)):
        sh = np.roll(x, lag, axis=0)
        if lag > 0:
            sh[:lag] = 0
        elif lag < 0:
            sh[lag:] = 0
        out[:, j * c:(j + 1) * c] = sh
    return out


class Linear:
    def fit(self, Xs, Ys, lam=10.0):
        A = np.concatenate([lag_features(x) for x in Xs])
        B = np.concatenate(Ys)
        self.W = np.linalg.solve(A.T @ A + lam * len(A) / 1000 * np.eye(A.shape[1]), A.T @ B)
        return self

    def predict(self, x):
        return lag_features(x) @ self.W


class GRU:
    def __init__(self, hidden=24, epochs=40, seed=0):
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        nn = torch.nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(6, 16, 9, padding=4)
                self.gru = nn.GRU(16, hidden, batch_first=True, bidirectional=True)
                self.head = nn.Linear(2 * hidden, 2)

            def forward(self, x):  # (b, n, 6)
                h = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
                h, _ = self.gru(h)
                return self.head(h)

        self.net = Net()
        self.epochs = epochs

    def fit(self, Xs, Ys):
        torch = self.torch
        X = torch.tensor(np.stack(Xs), dtype=torch.float32)
        Y = torch.tensor(np.stack(Ys), dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        n = len(X)
        bs = min(32, n)
        steps = max(150, self.epochs * max(1, n // bs))
        steps = min(steps, 1500)
        g = torch.Generator().manual_seed(0)
        for _ in range(steps):
            idx = torch.randint(0, n, (bs,), generator=g)
            loss = ((self.net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self

    def predict(self, x):
        torch = self.torch
        with torch.no_grad():
            return self.net(torch.tensor(x[None], dtype=torch.float32))[0].numpy()

    @property
    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())


def target(phi):
    return np.column_stack([np.cos(phi), np.sin(phi)])


def evaluate(model, Xs, phis) -> dict:
    hits, cors, hr_pred, hr_true = [], [], [], []
    for x, phi in zip(Xs, phis):
        if model == "fft":
            pred = x[:, 1]
            sig = -pred
        else:
            pred = model.predict(x)
            sig = pred[:, 0]
        h = true_hr(phi)
        hp = hr_of(nm.band(sig, 0.7, 3.5))
        hr_pred.append(hp)
        hr_true.append(h)
        hits.append(abs(hp - h) <= 5)
        if model != "fft":
            cors.append(np.corrcoef(sig, np.cos(phi))[0, 1])
    return {"within5": round(float(np.mean(hits)), 3),
            "corr_cos_phi": round(float(np.mean(cors)), 3) if cors else None, "n": len(hits),
            "hr_pred": hr_pred, "hr_true": hr_true}


def brief(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("hr_pred", "hr_true")}


def summarize(v: list[dict]) -> dict:
    """Pool the test folds. Anti-cheat numbers: HR error, and how well the predicted HR follows
    the true HR across windows (hr_track_r; a constant guess has none)."""
    n = sum(r["n"] for r in v)
    hp = np.concatenate([r["hr_pred"] for r in v])
    ht = np.concatenate([r["hr_true"] for r in v])
    out = {"within5": round(sum(r["within5"] * r["n"] for r in v) / n, 3), "n_test_windows": n,
           "hr_mae_bpm": round(float(np.mean(np.abs(hp - ht))), 2),
           "hr_track_r": round(float(np.corrcoef(hp, ht)[0, 1]), 3) if np.std(hp) > 0 else 0.0,
           "true_hr_sd_bpm": round(float(np.std(ht)), 2)}
    if v and v[0]["corr_cos_phi"] is not None:
        out["corr_cos_phi"] = round(float(np.mean([r["corr_cos_phi"] for r in v])), 3)
    return out


# ---------------------------------------------------------------- experiments


def experiment_real(root: Path, quick: bool, shift_s: float = 0.0, session: str = MAIN,
                    span: tuple[float, float] = (40.0, 315.0)) -> dict:
    """shift_s != 0 is the control: the targets come from the same beats shifted in time, so
    the rhythm (HR, HRV) is right but the timing is wrong. A model that really sees the pulse
    in the video should do well only without the shift."""
    s = root / "sessions" / MAIN
    t, X = channels(s)
    beats, _ = ft.load_reference(s)
    phi = ft.Reference(beats - shift_s).phase(t)
    keep = (t >= span[0]) & (t <= span[1])
    t, X, phi = t[keep], X[keep], phi[keep]
    blocks = np.array_split(np.arange(len(t)), 5)
    res = {k: [] for k in ("fft", "linear", "gru")}
    const = []  # cheat baseline: always guess the training windows' mean HR
    for b in range(5):
        def wins(idx, hop):
            out = []
            for i in range(idx[0], idx[-1] - WIN, hop):
                sl = slice(i, i + WIN)
                if np.isfinite(phi[sl]).all():
                    out.append((standardize(X[sl]), phi[sl]))
            return out
        test = wins(blocks[b], 30)
        train_idx = np.concatenate([blocks[j] for j in range(5) if j != b])
        # train windows must not straddle the test block
        train = []
        for j in range(5):
            if j != b and len(blocks[j]) > WIN:
                train += wins(blocks[j], 30)
        if not test or not train:
            continue
        Xs, Ys = [w[0] for w in train], [target(w[1]) for w in train]
        guess = float(np.mean([true_hr(w[1]) for w in train]))
        ht = [true_hr(w[1]) for w in test]
        const.append({"n": len(ht), "within5": float(np.mean([abs(guess - h) <= 5 for h in ht])),
                      "corr_cos_phi": None, "hr_pred": [guess] * len(ht), "hr_true": ht})
        lin = Linear().fit(Xs, Ys)
        gru = GRU(epochs=10 if quick else 30, seed=b).fit(Xs, Ys)
        for name, mdl in (("fft", "fft"), ("linear", lin), ("gru", gru)):
            res[name].append(evaluate(mdl, [w[0] for w in test], [w[1] for w in test]))
        del train_idx
    out = {k: summarize(v) for k, v in res.items() if v}
    out["constant_guess"] = summarize(const)
    return out


def experiment_curve(root: Path, quick: bool) -> dict:
    rng = np.random.default_rng(0)
    shape = finger_shape(root)
    pools = {}
    for name in SESSIONS:
        p = root / "sessions" / name
        if (p / "frames.csv").exists():
            t, X = channels(p)
            ok = (t > 3) & (t < t[-1] - 3)  # drop start/stop transients
            pools[name] = X[ok]
    main = pools[MAIN]
    test_noise = [pools[TEST_SESSION], main[-int(60 * FS):]]
    train_noise = [v for k, v in pools.items() if k != TEST_SESSION and k != MAIN] + [main[:-int(60 * FS)]]
    train_noise = np.concatenate(train_noise)
    total_min = len(train_noise) / FS / 60
    minutes = [m for m in (0.5, 1, 2, 4, 7) if m <= total_min + 1e-6]
    amps = [0.2, 0.5, 1.0]
    trng = np.random.default_rng(123)
    test_sets = {}
    for amp in amps:
        xs, ps = [], []
        for tn in test_noise:
            for sl in windows(tn, WIN // 2):
                x, phi = inject(tn[sl], amp, shape, trng)
                xs.append(standardize(x))
                ps.append(phi)
        test_sets[amp] = (xs, ps)
    out = {"train_noise_minutes_available": round(total_min, 1), "test_windows": len(test_sets[amps[0]][0]),
           "results": []}
    for amp in amps:
        base = evaluate("fft", *test_sets[amp])
        out["results"].append({"pulse_pct": amp, "minutes": 0, "model": "fft", **brief(base)})
        for mins in minutes:
            n = int(mins * 60 * FS)
            start = rng.integers(0, len(train_noise) - n + 1)
            pool = train_noise[start:start + n]
            Xs, Ys = [], []
            for sl in windows(pool, 30):  # 1 s hop; one pulse realization per window
                x, phi = inject(pool[sl], amp, shape, rng)
                Xs.append(standardize(x))
                Ys.append(target(phi))
            t0 = time.perf_counter()
            lin = Linear().fit(Xs, Ys)
            out["results"].append({"pulse_pct": amp, "minutes": mins, "model": "linear",
                                   **brief(evaluate(lin, *test_sets[amp]))})
            gru = GRU(epochs=8 if quick else 25).fit(Xs, Ys)
            out["results"].append({"pulse_pct": amp, "minutes": mins, "model": "gru", "params": gru.n_params,
                                   "train_s": round(time.perf_counter() - t0, 1), **brief(evaluate(gru, *test_sets[amp]))})
            r = out["results"][-2:]
            print(f"pulse {amp}%  {mins} min: baseline {base['within5']:.0%}  linear {r[0]['within5']:.0%}"
                  f"  gru {r[1]['within5']:.0%}  (corr {r[0]['corr_cos_phi']}, {r[1]['corr_cos_phi']})", flush=True)
    return out


def plot(curve: dict, real: dict, path: Path, control: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for i, amp in enumerate(sorted({r["pulse_pct"] for r in curve["results"]})):
        rs = [r for r in curve["results"] if r["pulse_pct"] == amp]
        base = [r for r in rs if r["model"] == "fft"][0]["within5"]
        for model, ls in (("linear", "--"), ("gru", "-")):
            pts = [(r["minutes"], r["within5"]) for r in rs if r["model"] == model]
            ax[0].plot(*zip(*pts), ls, marker="o", color=f"C{i}", label=f"{model}, pulse {amp}%")
        ax[0].axhline(base, color=f"C{i}", lw=0.8, ls=":", label=f"FFT baseline, pulse {amp}%")
    ax[0].axhline(0.1, color="0.4", lw=0.8, label="chance")
    ax[0].set_xlabel("minutes of synced training data (real webcam noise, injected pulse)")
    ax[0].set_ylabel("held-out 10 s windows with HR within 5 bpm")
    ax[0].set_title("B. learning curve")
    ax[0].legend(fontsize=7, ncol=2)
    names = list(real)
    xb = np.arange(len(names))
    ax[1].bar(xb - 0.2, [real[k]["within5"] for k in names], 0.4, color="C0", label="true beat timing")
    if control:
        ax[1].bar(xb + 0.2, [control[k]["within5"] for k in names], 0.4, color="0.6",
                  label="control: beats shifted 37 s")
    for i, k in enumerate(names):
        if "corr_cos_phi" in real[k]:
            ax[1].text(i - 0.2, real[k]["within5"] + 0.02, f"r {real[k]['corr_cos_phi']:.2f}", ha="center", fontsize=8)
        if control and "corr_cos_phi" in control[k]:
            ax[1].text(i + 0.2, control[k]["within5"] + 0.02, f"r {control[k]['corr_cos_phi']:.2f}", ha="center",
                       fontsize=8)
    ax[1].set_xticks(xb, names)
    ax[1].legend(fontsize=8)
    ax[1].axhline(0.1, color="0.4", lw=0.8, ls=":")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("A. real 5-minute session, finger beats as truth, 5-fold by time")
    ax[1].set_ylabel("held-out windows within 5 bpm")
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--session", default=MAIN, help="session folder under sessions/ (needs golden/ finger beats)")
    ap.add_argument("--span", default="40,315", help="seconds of the session to use")
    ap.add_argument("--real-only", action="store_true", help="skip the synthetic learning curve")
    a = ap.parse_args()
    span = tuple(float(v) for v in a.span.split(","))
    root = Path(__file__).resolve().parents[1]
    od = root / "ml"
    od.mkdir(exist_ok=True)
    print("A: real data ...", flush=True)
    real = experiment_real(root, a.quick, session=a.session, span=span)
    print(json.dumps(real, indent=1), flush=True)
    print("A control: beats shifted 37 s (right rhythm, wrong timing) ...", flush=True)
    control = experiment_real(root, a.quick, shift_s=37.0, session=a.session, span=span)
    print(json.dumps(control, indent=1), flush=True)
    if a.real_only:
        (od / f"real_{a.session}.json").write_text(json.dumps({"real": real, "real_control_shift37s": control}, indent=1))
        print(f"-> {od}")
        return
    print("B: learning curve ...", flush=True)
    curve = experiment_curve(root, a.quick)
    (od / "learning_curve.json").write_text(json.dumps({"real": real, "real_control_shift37s": control, "curve": curve}, indent=1))
    plot(curve, real, od / "learning_curve.png", control)
    print(f"-> {od}")


if __name__ == "__main__":
    main()
