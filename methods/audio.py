"""Steady displacement readout on the native loudspeaker sampling grid."""
import numpy as np
import experiment as FROZEN
from etvm import etvm_trajectory
MODEL = FROZEN.F
METHOD = FROZEN.METHOD


def native_spectrum_amplitude(spectrum, path=None):
    samples, nfft, peak = spectrum['samples'], spectrum['nfft'], spectrum['peak_index']
    if spectrum['hann'] or spectrum['zero_padding'] or nfft != samples:
        raise ValueError('Expected the original rectangular spectrum without zero padding')
    frequency_axis, magnitude = spectrum['frequency_axis_hz'], spectrum['magnitude']
    peak_magnitude = float(magnitude[peak])
    factor = 1. if peak == 0 or (samples % 2 == 0 and peak == samples // 2) else 2.
    result = dict(amplitude_px=factor * peak_magnitude / samples,
                  amplitude_fft_samples=samples, amplitude_fft_peak_index=peak,
                  amplitude_fft_peak_hz=float(frequency_axis[peak]),
                  amplitude_fft_peak_magnitude=peak_magnitude)
    if path is not None:
        np.savez_compressed(path, frequencies_hz=frequency_axis, magnitude=magnitude,
                            peak_index=peak, samples=samples, sampling_hz=spectrum['sampling_hz'])
        result['amplitude_spectrum_file'] = str(path)
    return result
