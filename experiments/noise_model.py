"""Noise model of the webcam pulse signal, using the iPhone finger beats as the truth.

    uv run python noise_model.py sessions/<session> [--span 60,220]

Idea: if we know when every heartbeat happened (finger peaks), the part of the webcam signal
that is the pulse must follow the beat phase phi(t) (0..2 pi per beat, follows heart-rate
changes). So for each colour channel we fit
    x_c(t) = sum_k  a_ck cos(k phi) + b_ck sin(k phi)   (k = 1..3)   + noise_c(t)
by least squares. The fit is the pulse model; what is left is the noise. Then:

  1 pulse      amplitude of the fitted pulse per channel (% of brightness), against
               controls where phi comes from the same beats shifted 15-60 s in time
               (rhythm kept, timing wrong). The 95th percentile of the controls is the
               smallest pulse this recording could have revealed.
  2 spectrum   noise amplitude spectral density (%/sqrt(Hz)), its 1/f slope, and how much
               noise sits in the heart-rate band, next to the finger for comparison
  3 channels   in-band noise correlation between R, G, B (box) and the whole frame. Highly
               correlated noise can be cancelled; independent noise cannot.
  4 pixels     box (~2,500 px) vs whole frame (~300,000 px): camera shot/read noise falls as
               1/sqrt(pixels); a smaller drop means the noise is in the scene (motion,
               lighting), not the sensor
  5 shape      Gaussian or not (kurtosis), and how stationary (noise level per 10 s window
               vs head motion and lighting)
  6 optimal    the channel weighting w = Sigma^-1 a that maximizes pulse SNR for this noise
               covariance (generalized least squares / matched filter), fitted on one half of
               the recording and tested on the other half
  7 simulate   generative noise: the real noise with randomized Fourier phases (same
               spectrum and channel covariance, Gaussianized), plus a pulse of known size
               with the finger's waveform and real beat timing. Detection rate of a 4 s FFT
               estimate vs pulse size gives the pulse amplitude a webcam setup must reach.

Writes <session>/noise/: noise_model.json, noise_model.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import kurtosis, spearmanr

import common as fl
import common as ft

FS = 30.0
BAND = (0.7, 3.5)
K = 3


def rel(x: np.ndarray) -> np.ndarray:
    """Relative change in percent, slow drift (<0.05 Hz) removed."""
    sos = butter(2, 0.05, "high", fs=FS, output="sos")
    return 100 * sosfiltfilt(sos, x / np.mean(x) - 1)


def band(x: np.ndarray, lo=BAND[0], hi=BAND[1]) -> np.ndarray:
    sos = butter(3, [lo, hi], "band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def design(phi: np.ndarray, k: int = K) -> np.ndarray:
    cols = []
    for j in range(1, k + 1):
        cols += [np.cos(j * phi), np.sin(j * phi)]
    return np.stack(cols, 1)


def fit_pulse(X: np.ndarray, phi: np.ndarray):
    """X (n, c). Least-squares harmonic fit on samples with known phase.
    Returns coef (2K, c), pulse (n, c) (zero where phase unknown), fundamental amplitude
    (c,) as peak-to-peak % of the fundamental, and the complex fundamental phasor (c,)."""
    ok = np.isfinite(phi)
    D = design(phi[ok])
    coef, *_ = np.linalg.lstsq(D, X[ok], rcond=None)
    pulse = np.zeros_like(X)
    pulse[ok] = D @ coef
    phasor = coef[0] - 1j * coef[1]
    return coef, pulse, 2 * np.abs(phasor), phasor


def ptp_model(coef: np.ndarray) -> np.ndarray:
    ph = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return np.ptp(design(ph) @ coef, axis=0)


def phase_randomize(N: np.ndarray, rng) -> np.ndarray:
    """Same power spectrum and cross-channel covariance, random Fourier phases (shared
    across channels so their coupling is kept)."""
    F = np.fft.rfft(N, axis=0)
    ph = np.exp(2j * np.pi * rng.uniform(size=F.shape[0]))[:, None]
    ph[0] = 1
    if len(N) % 2 == 0:
        ph[-1] = 1  # the Nyquist bin must stay real
    return np.fft.irfft(F * ph, n=len(N), axis=0)


def run(session: Path, span: tuple[float, float], n_null: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d = fl.load(session)
    t = d["t"]
    m = (t >= span[0]) & (t <= span[1])
    t = t[m]
    beats, ref_label = ft.load_reference(session)
    ref = ft.Reference(beats)
    phi = ref.phase(t)

    names = ["box R", "box G", "box B", "frame R", "frame G", "frame B"]
    X = np.column_stack([rel(d["roi"][m, i]) for i in range(3)] + [rel(d["full"][m, i]) for i in range(3)])
    finger = rel(d["finger_level"][m]) if "finger_level" in d else None
    out: dict = {"session": session.name, "span_s": span, "reference": ref_label,
                 "n_beats": int(((beats >= span[0]) & (beats <= span[1])).sum()),
                 "units": "percent of mean brightness"}

    # 1 pulse fit + controls
    coef, pulse, amp1, phasor = fit_pulse(X, phi)
    ptp = ptp_model(coef)
    null_amp = []
    for _ in range(n_null):
        sh = rng.uniform(15, 60) * rng.choice([-1, 1])
        null_amp.append(fit_pulse(X, ref.phase(t + sh))[2])
    null_amp = np.array(null_amp)
    det_limit = np.percentile(null_amp, 95, axis=0)
    out["pulse"] = {n: {"fundamental_ptp_pct": round(float(a), 4), "model_ptp_pct": round(float(p), 4),
                        "control_mean_pct": round(float(nm), 4), "detectable_pct_95": round(float(dl), 4),
                        "z": round(float((a - nm) / (ns + 1e-12)), 2),
                        "p": round(float((1 + (null_amp[:, i] >= a).sum()) / (1 + n_null)), 4)}
                    for i, (n, a, p, nm, ns, dl) in enumerate(zip(names, amp1, ptp, null_amp.mean(0),
                                                                    null_amp.std(0), det_limit))}
    if finger is not None:
        fc, fpulse, famp, _ = fit_pulse(finger[:, None], phi)
        fnull = np.array([fit_pulse(finger[:, None], ref.phase(t + rng.uniform(15, 60) * rng.choice([-1, 1])))[2][0]
                          for _ in range(100)])
        fres = finger - fpulse[:, 0]
        out["finger"] = {"fundamental_ptp_pct": round(float(famp[0]), 3), "model_ptp_pct": round(float(ptp_model(fc)[0]), 3),
                         "z": round(float((famp[0] - fnull.mean()) / fnull.std()), 1),
                         "pulse_share_of_inband_variance": round(float(1 - band(fres).var() / band(finger).var()), 3)}

    # residual noise
    N = X - pulse
    Nb = band(N)
    # 2 spectrum
    f, P = welch(N, FS, nperseg=int(20 * FS), axis=0)
    asd = np.sqrt(P)  # %/sqrt(Hz)
    fit_band = (f > 0.1) & (f < 5)
    slopes = [float(np.polyfit(np.log10(f[fit_band]), np.log10(P[fit_band, i]), 1)[0]) for i in range(P.shape[1])]
    out["noise"] = {n: {"inband_rms_pct": round(float(Nb[:, i].std()), 4),
                        "psd_slope_alpha": round(-s, 2),
                        "asd_at_hr_pct_per_rtHz": round(float(np.interp(95 / 60, f, asd[:, i])), 4),
                        "kurtosis_excess": round(float(kurtosis(Nb[:, i])), 2),
                        "inband_snr_db": round(float(10 * np.log10((band(pulse[:, i]).var() + 1e-15) / Nb[:, i].var())), 1)}
                    for i, (n, s) in enumerate(zip(names, slopes))}
    if finger is not None:
        ff, Pf = welch(fres, FS, nperseg=int(20 * FS))
    # 3 channels
    C = np.corrcoef(Nb.T)
    out["inband_noise_corr"] = {"names": names, "matrix": np.round(C, 3).tolist()}
    # 4 pixels
    bx = d["box"][m]
    box_px = float(np.median((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])))
    frame_px = 640 * 480
    ratio = Nb[:, 1].std() / Nb[:, 4].std()
    out["pixel_scaling"] = {"box_px": box_px, "frame_px": frame_px,
                            "noise_ratio_box_over_frame_green": round(float(ratio), 2),
                            "if_sensor_noise_expected": round(float(np.sqrt(frame_px / box_px)), 1)}
    # 5 stationarity vs causes
    cov = fl.covariates(d)
    win = int(10 * FS)
    rows = []
    for i0 in range(0, len(t) - win, win // 2):
        sl = slice(i0, i0 + win)
        gsl = np.flatnonzero(m)[sl]
        rows.append((Nb[sl, 1].std(), np.mean(cov["motion_px_s"][gsl]), np.std(cov["light_change"][gsl]),
                     np.mean(cov["box_size_px"][gsl])))
    R = np.array(rows)
    out["noise_vs_conditions"] = {}
    for j, k in enumerate(("head_motion", "lighting_flicker", "box_size"), 1):
        r = spearmanr(R[:, 0], R[:, j])
        out["noise_vs_conditions"][k] = {"spearman": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4)}
    out["noise_level_cv"] = round(float(R[:, 0].std() / R[:, 0].mean()), 2)

    # 6 optimal combination, fit on one half, test on the other
    half = len(t) // 2
    res6 = {}
    for name_, (A, B) in {"fit 1st half, test 2nd": (slice(0, half), slice(half, None)),
                          "fit 2nd half, test 1st": (slice(half, None), slice(0, half))}.items():
        _, pA, _, aA = fit_pulse(X[A], phi[A])
        S = np.cov(band(X[A] - pA).T)
        wc = np.linalg.solve(S, aA)  # matched filter for the pulse phasor in this noise
        # channels pulse nearly in or out of phase with each other; rotate so the strongest
        # weight is real, and keep the real part as one set of channel weights
        wc = wc * np.exp(-1j * np.angle(wc[np.argmax(np.abs(wc))]))
        w = wc.real
        y = X[B] @ w
        yA = X[A] @ w
        amp_B = fit_pulse(y[:, None], phi[B])[2][0] / y.std()
        null_B = np.array([fit_pulse(y[:, None], ref.phase(t[B] + rng.uniform(15, 60) * rng.choice([-1, 1])))[2][0]
                           for _ in range(150)]) / y.std()
        g = X[B][:, 1]
        amp_g = fit_pulse(g[:, None], phi[B])[2][0] / g.std()
        null_g = np.array([fit_pulse(g[:, None], ref.phase(t[B] + rng.uniform(15, 60) * rng.choice([-1, 1])))[2][0]
                           for _ in range(150)]) / g.std()
        res6[name_] = {"weights": dict(zip(names, np.round(w / np.abs(w).max(), 3).tolist())),
                       "optimal_z_on_test": round(float((amp_B - null_B.mean()) / null_B.std()), 2),
                       "box_green_z_on_test": round(float((amp_g - null_g.mean()) / null_g.std()), 2),
                       "in_sample_pulse_over_sd": round(float(fit_pulse(yA[:, None], phi[A])[2][0] / yA.std()), 3)}
    out["optimal_combination"] = res6

    # 7 simulation: detection rate vs pulse amplitude
    tmpl_wave = None
    if finger is not None:
        tmpl_wave = fc[:, 0] / ptp_model(fc)[0]  # finger pulse shape, unit peak-to-peak
    amps = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    sim = {}
    green_noise = N[:, [1]]
    ok = np.isfinite(phi)
    phi0 = np.where(ok, phi, 0)
    shape = design(phi0) @ tmpl_wave if tmpl_wave is not None else np.cos(phi0)
    shape = np.where(ok, shape, 0)
    n = int(4 * FS)
    for A_ in amps:
        hits, tot = 0, 0
        for rep in range(3):
            noise = phase_randomize(green_noise, rng)[:, 0]
            x = band(noise + A_ * shape)
            for i0 in range(0, len(t) - n, n):
                sl = slice(i0, i0 + n)
                if ok[sl].mean() < 0.9:
                    continue
                r_ = ft.reference_hr(beats, t[i0] - 2, t[i0 + n - 1] + 2)
                if not np.isfinite(r_):
                    continue
                tot += 1
                hits += abs(fl.m_fft(x[sl]) - r_) <= 5
        sim[str(A_)] = round(hits / max(tot, 1), 3)
    out["simulated_detection_4s_fft"] = {"pulse_ptp_pct_vs_within5_rate": sim,
                                         "noise": "real box-green noise, Fourier phases randomized",
                                         "chance": 0.1}
    out["_plot"] = {"f": f, "asd": asd, "names": names, "ff": ff if finger is not None else None,
                    "asdf": np.sqrt(Pf) if finger is not None else None, "R": R, "C": C, "pulse": pulse, "X": X,
                    "t": t, "phi": phi, "null_amp": null_amp, "amp1": amp1, "sim": sim}
    return out


def plot(out: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = out["_plot"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    a = ax[0, 0]
    for i, n in enumerate(P["names"]):
        a.loglog(P["f"][1:], P["asd"][1:, i], color=["C3", "C2", "C0", "C3", "C2", "C0"][i],
                 ls="-" if i < 3 else ":", label=n)
    if P["ff"] is not None:
        a.loglog(P["ff"][1:], P["asdf"][1:], "k", lw=1, label="finger residual")
    a.axvspan(*BAND, color="0.92")
    a.set_xlabel("Hz")
    a.set_ylabel("noise ASD (% / sqrt Hz)")
    a.set_title("1. residual noise spectrum (pulse removed)")
    a.legend(fontsize=7)
    a = ax[0, 1]
    pul = out["pulse"]
    x_ = np.arange(len(P["names"]))
    a.bar(x_ - 0.2, [pul[n]["fundamental_ptp_pct"] for n in P["names"]], 0.4, label="fitted pulse (fundamental p-p)")
    a.bar(x_ + 0.2, [pul[n]["detectable_pct_95"] for n in P["names"]], 0.4, color="0.7", label="95% of time-shifted controls")
    a.set_xticks(x_, P["names"], rotation=30, fontsize=8)
    a.set_ylabel("% of brightness")
    a.set_title("2. pulse amplitude vs what noise alone gives")
    a.legend(fontsize=7)
    a = ax[0, 2]
    im = a.imshow(P["C"], vmin=-1, vmax=1, cmap="coolwarm")
    a.set_xticks(x_, P["names"], rotation=45, fontsize=7)
    a.set_yticks(x_, P["names"], fontsize=7)
    for i in range(len(x_)):
        for j in range(len(x_)):
            a.text(j, i, f"{P['C'][i, j]:.2f}", ha="center", va="center", fontsize=7)
    a.set_title("3. in-band noise correlation")
    fig.colorbar(im, ax=a, fraction=0.04)
    a = ax[1, 0]
    ph = np.linspace(0, 1, 32, endpoint=False)
    phi = P["phi"]
    ok = np.isfinite(phi)
    for i, c in ((1, "C2"), (4, "C2")):
        tmpl, _ = ft.fold(band(P["X"][:, i]), phi)
        a.plot(ph, tmpl, c, ls="-" if i < 3 else ":", label=P["names"][i] + " folded")
        tm2, _ = ft.fold(P["pulse"][:, i], phi)
        a.plot(ph, tm2, c, lw=3, alpha=0.3)
    a.set_xlabel("beat phase (0 = finger peak)")
    a.set_ylabel("%")
    a.set_title("4. folded webcam green (thin) and fitted pulse model (thick)")
    a.legend(fontsize=7)
    a = ax[1, 1]
    R = P["R"]
    a.scatter(R[:, 1], R[:, 0], s=10, label="head motion px/s")
    a2 = a.twiny()
    a2.scatter(R[:, 2] * 100, R[:, 0], s=10, color="C2", label="lighting flicker %")
    a.set_ylabel("in-band noise rms, box green (%)")
    a.set_xlabel("head motion (px/s) blue;  lighting flicker (%) green on top axis")
    nv = out["noise_vs_conditions"]
    a.set_title(f"5. noise per 10 s vs conditions  (motion rho {nv['head_motion']['spearman']:+.2f}, "
                f"light rho {nv['lighting_flicker']['spearman']:+.2f})", fontsize=9)
    a = ax[1, 2]
    sim = P["sim"]
    a.semilogx([float(k) for k in sim], list(sim.values()), "o-")
    a.axhline(0.1, color="0.5", ls=":", label="chance")
    a.axhline(0.9, color="0.5", ls="--", label="90% of 4 s windows right")
    meas = out["pulse"]["box G"]["fundamental_ptp_pct"]
    a.axvline(max(meas, 0.02), color="C3", label=f"fitted box-green pulse {meas:.3f}%")
    a.set_xlabel("pulse peak-to-peak (% of brightness), finger waveform, real beat timing")
    a.set_ylabel("fraction of 4 s FFT estimates within 5 bpm")
    a.set_title("6. simulated: real noise + pulse of known size")
    a.legend(fontsize=7)
    fig.suptitle(f"{out['session']}  {out['span_s'][0]:g}-{out['span_s'][1]:g} s, {out['n_beats']} "
                 f"{out['reference']} beats as truth")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--span", default="60,220")
    a = ap.parse_args()
    span = tuple(float(v) for v in a.span.split(","))
    out = run(a.session, span)
    od = a.session / "noise"
    od.mkdir(exist_ok=True)
    plot(out, od / "noise_model.png")
    out.pop("_plot")
    (od / "noise_model.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"-> {od}")


if __name__ == "__main__":
    main()
