import hashlib
import numpy as np
import experiment as FROZEN
import etvm
MODEL = FROZEN.F
METHOD = FROZEN.METHOD
def gpe_zero_spatial_border(events, duration, roi, reference_us, config=None,
                            phase_aggregation='pixel_unwrap_dynamic'):
    """Apply the frozen first-frame GPE flow with zeros outside the measured ROI."""
    config = METHOD if config is None else config
    events, times = MODEL.prepare_events(events, duration, roi, reference_us, polarity=1)
    frame_count, indices, x, y, _ = MODEL.frame_coordinates(
        events, times, duration, roi, config.frame_dt_s,
    )
    counts = np.bincount(indices, minlength=frame_count)
    valid = np.flatnonzero(counts >= max(1, config.gpe_min_events))
    if len(valid) < max(2, config.minimum_valid_windows):
        raise ValueError('GPE有效帧不足')

    cv2 = MODEL.cv2
    xmin, xmax, ymin, ymax = roi
    kernels = [
        cv2.getGaborKernel(config.gpe_kernel_size, config.gpe_sigma_px, np.pi / 2.,
                           config.gpe_wavelength_px, config.gpe_aspect_ratio, phase)
        for phase in (0., np.pi / 2.)
    ]
    observed = []
    for index in valid:
        frame = np.zeros((ymax - ymin, xmax - xmin), dtype=np.float32)
        inside = indices == index
        np.add.at(frame, (y[inside], x[inside]), 1.)
        frame = cv2.GaussianBlur(frame, (5, 5), 0, borderType=cv2.BORDER_CONSTANT)
        real = cv2.filter2D(frame, cv2.CV_32F, kernels[0], borderType=cv2.BORDER_CONSTANT)
        imag = cv2.filter2D(frame, cv2.CV_32F, kernels[1], borderType=cv2.BORDER_CONSTANT)
        observed.append((real + 1j * imag).astype(np.complex64))

    responses = np.asarray(observed)
    if len(valid) != frame_count:
        interpolate = MODEL.interp1d(valid, responses, axis=0, kind='linear', bounds_error=False,
                                     fill_value=(responses[0], responses[-1]))
        responses = interpolate(np.arange(frame_count)).astype(np.complex64)
    median_strength = np.median(np.abs(responses), axis=0)
    first = int(valid[0])
    reference = responses[first]
    reference_strength = np.abs(reference)
    reliable = ((median_strength >= np.percentile(median_strength, config.gpe_reliable_percentile))
                & (reference_strength > 1e-8))
    if not reliable.any():
        raise ValueError('第一有效帧无可靠相位参考')
    cross = responses[:, reliable] * np.conj(reference[reliable])[None, :]
    phase_coherence = None
    if phase_aggregation == 'first_reference_circular':
        # Keep the first observed frame as the only phase reference.
        # Average wrapped phases on the unit circle before one temporal unwrap;
        # fixed reference weights avoid mixing per-pixel 2*pi branches with changing weights.
        unit_phase = cross / np.maximum(np.abs(cross), 1e-12)
        weights = reference_strength[reliable].astype(float)
        weights /= weights.sum()
        mean_phase = unit_phase @ weights
        phase_coherence = np.abs(mean_phase)
        phase_trace = np.unwrap(np.angle(mean_phase))
        phase_trace -= phase_trace[first]
    elif phase_aggregation == 'pixel_unwrap_dynamic':
        phase = np.unwrap(np.angle(cross), axis=0)
        phase -= phase[first:first+1]
        weights = np.sqrt(np.abs(responses[:, reliable]) * reference_strength[reliable][None, :])
        phase_trace = (phase * weights).sum(axis=1) / (weights.sum(axis=1) + 1e-12)
    else:
        raise ValueError(f'Unknown GPE phase aggregation: {phase_aggregation}')
    displacement = phase_trace * config.gpe_wavelength_px / (2. * np.pi)
    times = np.arange(frame_count, dtype=float) * config.frame_dt_s
    spectrum = MODEL.spectral_readout_continuous(times, displacement, config.frequency_band_hz)
    return dict(times=times, displacement=displacement, frequency_hz=spectrum['frequency_hz'],
                spectrum=spectrum, valid_window_times=times[valid],
                phase_aggregation=phase_aggregation, phase_coherence=phase_coherence,
                input_sha256=hashlib.sha256(events.tobytes()).hexdigest())

def etvm_trajectory(events, duration, roi, reference, node_screening=False):
    """Reconstruct cluster nodes; screening is retained only for legacy experiments."""
    nodes, coverage = etvm.capture_cluster_nodes(
        events, duration, roi, reference, etvm.FIXED_CLUSTER_SIZE,
    )
    boundary = etvm.single_event_nodes(events, reference)
    if len(nodes):
        times = boundary[:, 0]
        boundary = boundary[(times < nodes[:, 0].min()) | (times > nodes[:, 0].max())]
    joined = np.concatenate((nodes, boundary))
    if node_screening:
        raise ValueError('The paper uses unscreened audio nodes')
    else:
        # Real-audio evaluation: do not treat low-count signal windows as background.
        # Clustering, block ownership, boundary nodes, interpolation and FFT stay unchanged.
        screened = joined
        info = dict(etvm_retained_clusters=len(nodes), etvm_removed_clusters=0)
    info['etvm_node_screening'] = bool(node_screening)
    info['etvm_boundary_nodes'] = len(boundary)

    # The noise benchmark reconstructs on a 16 kHz grid before native FFT readout.
    times, inverse = np.unique(screened[:, 0], return_inverse=True)
    if len(times) < 2:
        raise ValueError('Fewer than two distinct node times')
    y = np.bincount(inverse, weights=screened[:, 1]) / np.bincount(inverse)
    fs = METHOD.etvm_resampling_hz
    first, last = int(np.ceil(times[0] * fs)), int(np.floor(times[-1] * fs))
    grid = np.arange(first, last + 1) / fs
    if len(grid) < 3:
        raise ValueError('Too few regular samples for a spectrum')
    position = np.interp(grid, times, y)
    displacement = position - position.mean()
    fft = MODEL.spectral_readout(grid, displacement, METHOD.frequency_band_hz)
    return dict(frequency_hz=fft['frequency_hz'], times=grid, displacement=displacement, spectrum=fft,
                cluster_event_coverage=coverage, nodes=screened, knot_time=times,
                knot_position_y=y, **info)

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
