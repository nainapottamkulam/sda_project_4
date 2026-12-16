import numpy as np
from scipy.signal import welch
from scipy.integrate import simpson


def get_band_power(eeg_signal, fs=256):
    freqs, psd = welch(eeg_signal, fs=fs, nperseg=fs * 2, axis=0)

    bands = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 12),
        'beta': (13, 30),
    }

    num_channels = eeg_signal.shape[1]
    channel_results = {}

    for ch in range(num_channels):
        band_powers = {}
        for band, (low, high) in bands.items():
            idx_band = np.logical_and(freqs >= low, freqs <= high)
            band_powers[band] = simpson(psd[idx_band, ch], x=freqs[idx_band])

        # Compute all four ratios
        band_powers['theta_beta_ratio'] = band_powers['theta'] / band_powers['beta']
        band_powers['delta_beta_ratio'] = band_powers['delta'] / band_powers['beta']
        band_powers['alpha_beta_ratio'] = band_powers['alpha'] / band_powers['beta']
        band_powers['theta_alpha_ratio'] = band_powers['theta'] / band_powers['alpha']

        channel_results[f'Channel_{ch + 1}'] = band_powers

    return channel_results