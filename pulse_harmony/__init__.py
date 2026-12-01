"""pulse-harmony: one heart, three sensors.

Reference implementations of the functions behind the Pulse Harmony page. The TypeScript
module in ts/ is a line-for-line port that runs in the browser; fixtures/ keeps the two
in step.
"""

from .align import beat_residuals, clock_fit, interval_correlation, lock_alignment, refine_offset, xcorr_lag
from .beats import (acf_rate, detect_beats, find_peaks, instantaneous_bpm, rate_from_beats, spectral_rate,
                    subsample_peaks, window_quality, windowed_beat_hr, windowed_hr)
from .harmony import harmony, interval_agreement, match_beats, rate_agreement
from .signal import HR_BAND, METHODS, bandpass, butter_bandpass_sos, detrend_ma, pulse_signal, resample_uniform
from .triad import FORMAT, load, process, process_source, save

__all__ = [
    "HR_BAND", "METHODS", "FORMAT",
    "resample_uniform", "detrend_ma", "butter_bandpass_sos", "bandpass", "pulse_signal",
    "subsample_peaks", "find_peaks", "detect_beats", "rate_from_beats", "instantaneous_bpm",
    "spectral_rate", "windowed_hr", "windowed_beat_hr", "window_quality", "acf_rate",
    "clock_fit", "refine_offset", "beat_residuals", "interval_correlation", "lock_alignment", "xcorr_lag",
    "match_beats", "interval_agreement", "rate_agreement", "harmony",
    "load", "save", "process", "process_source",
]
