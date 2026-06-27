"""
Feature extraction from raw ECG signals.

Extracts 17 statistical and frequency-domain features per heartbeat segment.
"""

import numpy as np
from scipy import stats
from scipy.fft import fft


FEATURE_NAMES = [
    'mean', 'std', 'max', 'min', 'skewness', 'kurtosis', 'rms',
    'peak_to_peak', 'q25', 'q75', 'iqr',
    'fft_mean', 'fft_std', 'fft_max', 'fft_energy',
    'peak_index', 'peak_value'
]


def extract_features_single(signal: np.ndarray) -> list:
    """
    Extract 17 features from a single ECG signal segment.

    Parameters
    ----------
    signal : np.ndarray
        1D array of ECG amplitude values (187 timesteps).

    Returns
    -------
    list of float
        17 extracted features.
    """
    # ── Time domain ───────────────────────────────────────
    mean  = np.mean(signal)
    std   = np.std(signal)
    maxv  = np.max(signal)
    minv  = np.min(signal)
    skew  = stats.skew(signal)
    kurt  = stats.kurtosis(signal)
    rms   = np.sqrt(np.mean(signal ** 2))
    p2p   = maxv - minv
    q25   = np.percentile(signal, 25)
    q75   = np.percentile(signal, 75)
    iqr   = q75 - q25

    # ── Frequency domain (FFT) ────────────────────────────
    fft_vals   = np.abs(fft(signal))[:len(signal) // 2]
    fft_mean   = np.mean(fft_vals)
    fft_std    = np.std(fft_vals)
    fft_max    = np.max(fft_vals)
    fft_energy = np.sum(fft_vals ** 2)

    # ── Peak features ─────────────────────────────────────
    peak_idx = np.argmax(signal)
    peak_val = signal[peak_idx]

    return [
        mean, std, maxv, minv, skew, kurt, rms,
        p2p, q25, q75, iqr,
        fft_mean, fft_std, fft_max, fft_energy,
        peak_idx, peak_val
    ]


def extract_features(X: np.ndarray) -> np.ndarray:
    """
    Extract features from a batch of ECG signal segments.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_timesteps)
        Raw ECG signal matrix.

    Returns
    -------
    np.ndarray of shape (n_samples, 17)
        Feature matrix.
    """
    return np.array([extract_features_single(signal) for signal in X])
