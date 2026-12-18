"""P moveout correction in (time, trace) coordinates, without dropping samples.

Conceptual reference: openWFS slide_mo / slide_mo_reverse and sampling_x.
This implementation uses padded fractional Fourier delays, not image rotation
or openWFS's integer truncation. No openWFS code or weights are required.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy.ndimage import gaussian_filter1d, median_filter


def _volume(data):
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or min(data.shape) < 1 or not np.isfinite(data).all():
        raise ValueError('Expected a nonempty finite (time, trace) array.')
    return data


def read_p_curve(path, ntraces):
    """Read .npy (one time per trace) or CSV trace,sample (zero-based picks).

    Times are in samples, relative to the first recorded sample. Sparse CSV
    picks must cover both end traces; linear interpolation fills the interior.
    An arbitrary constant in the time curve does not affect the transform.
    """
    path = Path(path)
    if path.suffix.lower() == '.npy':
        curve = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == '.csv':
        picks = np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8-sig')
        if picks.dtype.names != ('trace', 'sample'):
            raise ValueError('P-pick CSV header must be exactly trace,sample (zero-based).')
        picks = np.atleast_1d(picks)
        x, t = np.asarray(picks['trace']), np.asarray(picks['sample'])
        order = np.argsort(x)
        x, t = x[order], t[order]
        if (not len(x) or not np.isfinite(x).all() or not np.isfinite(t).all()
                or np.any(x != np.floor(x)) or np.any(np.diff(x) <= 0)
                or x[0] != 0 or x[-1] != ntraces - 1):
            raise ValueError('CSV needs unique integer trace indices covering 0 through ntraces-1.')
        curve = np.interp(np.arange(ntraces), x, t)
    else:
        raise ValueError('P curve must be a .npy vector or a trace,sample CSV.')
    curve = np.asarray(curve, dtype=np.float64)
    if curve.shape != (ntraces,) or not np.isfinite(curve).all():
        raise ValueError(f'P curve must have exactly {ntraces} finite samples.')
    return curve


@dataclass(frozen=True)
class MoveoutTransform:
    original_shape: tuple
    curve_samples: np.ndarray
    shifts_samples: np.ndarray
    padded_samples: int
    guard: int

    @classmethod
    def create(cls, shape, curve_samples, guard=64, max_expansion=4.0):
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError('Expected nonempty (time, trace) shape.')
        curve = np.asarray(curve_samples, dtype=np.float64).copy()
        if curve.shape != (shape[1],) or not np.isfinite(curve).all():
            raise ValueError('One finite P arrival sample is required per trace.')
        if not isinstance(guard, int) or guard < 0:
            raise ValueError('guard must be a nonnegative integer.')
        if not np.isfinite(max_expansion) or max_expansion < 1:
            raise ValueError('max_expansion must be finite and >= 1.')
        # A P event at t=curve[x]+constant becomes horizontal at
        # u=constant+max(curve)+guard. All shifts are nonnegative.
        relative = curve - curve[0]
        shifts = relative.max() - relative
        if not np.isfinite(shifts).all():
            raise ValueError('P curve span overflowed.')
        if np.all(shifts == 0):
            return cls(tuple(shape), curve, shifts, shape[0], 0)
        length = shape[0] + int(np.ceil(shifts.max())) + 2 * guard
        # Odd FFT length avoids the real-valued Nyquist-bin ambiguity under
        # fractional delays and makes the full padded forward/inverse reversible.
        length += 1 - length % 2
        if length > max_expansion * shape[0]:
            raise ValueError(f'Moveout needs {length} time samples for input {shape[0]}; '
                             'check slope/pick units or increase --max-expansion.')
        return cls(tuple(shape), curve, shifts, length, guard)

    @property
    def flat_shape(self):
        return (self.padded_samples, self.original_shape[1])

    def _shift(self, data, direction):
        if np.all(self.shifts_samples == 0):
            return data.copy()
        result = np.empty_like(data)
        frequency = fft.rfftfreq(self.padded_samples)[:, None]
        for start in range(0, data.shape[1], 64):
            stop = min(start + 64, data.shape[1])
            phase = np.exp(-2j * np.pi * frequency *
                           (direction * self.shifts_samples[None, start:stop])).astype(np.complex64)
            spectrum = fft.rfft(data[:, start:stop], axis=0)
            result[:, start:stop] = fft.irfft(spectrum * phase, n=self.padded_samples, axis=0)
        return result

    def flatten(self, data):
        data = _volume(data)
        if data.shape != self.original_shape:
            raise ValueError('Input shape does not match the moveout transform.')
        padded = np.zeros(self.flat_shape, dtype=np.float32)
        padded[self.guard:self.guard + data.shape[0]] = data
        return self._shift(padded, 1)

    def restore(self, data):
        data = _volume(data)
        if data.shape != self.flat_shape:
            raise ValueError('Flattened shape does not match the moveout transform.')
        restored = self._shift(data, -1)
        return np.ascontiguousarray(restored[self.guard:self.guard + self.original_shape[0]])

    def metadata(self):
        return {'method': 'zero-padded fractional Fourier moveout (not rigid rotation)',
                'formula': 'u = t + max(p_curve) - p_curve[trace] + guard',
                'original_shape_time_trace': list(self.original_shape),
                'flat_shape_time_trace': list(self.flat_shape),
                'guard_samples': self.guard,
                'moveout_span_samples': float(np.ptp(self.curve_samples)),
                'boundary': 'expanded time axis; full padded field retained until inverse; '
                            'fractional sinc tails use periodic FFT boundary within the guard'}


def _weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, q * cumulative[-1])]])


def estimate_p_arrival_curve(p_wave, max_slope=8.0, time_window=None, onset_fraction=0.25):
    """Track the first strong coherent onset of a preliminary P prediction.

    This is an alignment reference, not a calibrated first-break picker. The
    smoothed analytic envelope removes polarity dependence; spatial medians and
    outlier interpolation suppress isolated noisy/dead traces. A supplied time
    window is useful when the desired P event is not the first strong arrival.
    """
    data = _volume(p_wave)
    if not np.isfinite(max_slope) or max_slope <= 0:
        raise ValueError('auto_max_slope must be finite and > 0.')
    if not 0 < onset_fraction < 1:
        raise ValueError('onset_fraction must be between 0 and 1.')
    begin, end = time_window if time_window is not None else (0, data.shape[0])
    if not 0 <= begin < end <= data.shape[0]:
        raise ValueError('Auto time window must satisfy 0 <= start < stop <= nt.')
    data = data[begin:end]
    nt, nx = data.shape
    if nt < 32 or nx < 3 or not np.any(data):
        raise ValueError('Auto arrival needs nonzero P data, >=32 samples and >=3 traces; '
                         'provide --p-slope or --p-curve.')
    envelope = gaussian_filter1d(np.abs(signal.hilbert(data, axis=0)), 3.0, axis=0)
    peaks = envelope.max(axis=0)
    good_energy = peaks > max(float(np.median(peaks)) * 1e-3, float(peaks.max()) * 1e-6)
    normalized = envelope / np.maximum(peaks, np.finfo(np.float32).tiny)[None, :]
    spatial_width = min(9, nx if nx % 2 else nx - 1)
    coherent = median_filter(normalized, size=(1, spatial_width), mode='nearest')
    threshold = onset_fraction * coherent.max(axis=0)
    crossed = coherent >= threshold[None, :]
    first = np.argmax(crossed, axis=0)
    # Subsample interpolation at the envelope threshold crossing.
    columns = np.arange(nx)
    before = coherent[np.maximum(0, first - 1), columns]
    after = coherent[first, columns]
    fraction = np.clip((threshold - before) / np.maximum(after - before, 1e-12), 0, 1)
    raw = first - 1 + fraction + begin
    valid = good_energy & (first >= 4) & (first < nt - 4)
    if valid.sum() < max(3, nx // 2):
        raise ValueError('Too few reliable P onsets; narrow --auto-time-window or provide manual picks.')
    filled = np.interp(columns, columns[valid], raw[valid])
    curve_width = min(31, nx if nx % 2 else nx - 1)
    local_median = median_filter(filled, size=curve_width, mode='nearest')
    deviations = np.abs(filled - local_median)
    tolerance = max(8.0, 4 * float(np.median(deviations[valid])))
    valid &= deviations <= tolerance
    if valid.sum() < max(3, nx // 2):
        raise ValueError('P onset curve is incoherent; provide --p-curve or --p-slope.')
    filled = np.interp(columns, columns[valid], raw[valid])
    # Smooth the moveout rather than the wavefield. This never smooths model
    # inputs or the final amplitudes across traces.
    curve = gaussian_filter1d(filled, sigma=max(1.0, curve_width / 6), mode='nearest')
    slope = np.diff(curve)
    if np.max(np.abs(slope)) > max_slope:
        raise ValueError('Automatic P curve exceeds --auto-max-slope; inspect picks/time window '
                         'or supply a manual curve.')
    return curve, {'source': 'preliminary RSNet P prediction; first strong coherent onset curve',
                   'onset_fraction': onset_fraction, 'time_window_samples': [begin, end],
                   'accepted_traces': int(valid.sum()), 'total_traces': nx,
                   'interpolated_traces': int(nx - valid.sum()),
                   'median_slope_samples_per_trace': float(np.median(slope)),
                   'slope_q10_q90_samples_per_trace': np.percentile(slope, [10, 90]).tolist(),
                   'onset_fit_median_abs_samples': float(np.median(np.abs(curve[valid] - raw[valid]))),
                   'limitation': 'Model-guided first strong P onset, not verified physical first breaks; '
                                 'inspect the plotted curve and supply picks if it follows the wrong event.'}


def estimate_p_slope(p_wave, max_slope=8.0, time_window=None):
    """Robust dominant *linear* slope from a preliminary P prediction.

    Positive = later arrivals as trace index increases. Windowed signed cross
    correlations measure lags across nearby traces. This does not identify P
    from raw P+S; callers must supply a P estimate or manually picked curve.
    """
    data = _volume(p_wave)
    if not np.isfinite(max_slope) or max_slope <= 0:
        raise ValueError('auto_max_slope must be finite and > 0.')
    if time_window is not None:
        begin, end = time_window
        if not 0 <= begin < end <= data.shape[0]:
            raise ValueError('Auto time window must satisfy 0 <= start < stop <= nt.')
        data = data[begin:end]
    nt, nx = data.shape
    if nt < 32 or nx < 3 or not np.any(data):
        raise ValueError('Auto slope needs nonzero P data, >=32 time samples and >=3 traces; '
                         'provide --p-slope or --p-curve.')
    window = min(512, nt)
    gap = min(4, nx - 1, max(1, int((window // 4 - 1) / max_slope)))
    lag_limit = int(np.ceil(max_slope * gap)) + 1
    if lag_limit >= window // 2:
        raise ValueError('auto_max_slope is too large for this time window.')
    starts = np.unique(np.r_[np.arange(0, nt - window + 1, max(1, window // 2)), nt - window])
    # Bound estimation cost on long records, preserving original sample units.
    if len(starts) > 32:
        starts = starts[np.linspace(0, len(starts) - 1, 32).astype(int)]
    traces = np.unique(np.linspace(0, nx - gap - 1, min(128, nx - gap)).astype(int))
    taper = np.hanning(window)
    candidates, weights, correlations = [], [], []
    energy_floor = float(np.max(np.abs(data))) ** 2 * window * 1e-8
    for start in starts:
        for x in traces:
            a = data[start:start + window, x].astype(np.float64)
            b = data[start:start + window, x + gap].astype(np.float64)
            a, b = (a - a.mean()) * taper, (b - b.mean()) * taper
            ea, eb = np.dot(a, a), np.dot(b, b)
            if min(ea, eb) <= energy_floor:
                continue
            normalizer = np.sqrt(ea * eb)
            cc = signal.correlate(b, a, mode='full', method='fft') / normalizer
            mid = window - 1
            local = cc[mid - lag_limit:mid + lag_limit + 1]
            peak = int(np.argmax(local))
            if peak in (0, len(local) - 1) or local[peak] < 0.6:
                continue
            left, center, right = local[peak - 1:peak + 2]
            curvature = left - 2 * center + right
            fraction = 0.5 * (left - right) / curvature if curvature < -1e-12 else 0.0
            slope = (peak - lag_limit + np.clip(fraction, -0.5, 0.5)) / gap
            if abs(slope) > max_slope:
                continue
            candidates.append(slope)
            weights.append(normalizer * center ** 2)
            correlations.append(center)
    if len(candidates) < 4:
        raise ValueError('No reliable P slope: fewer than four coherent windows; '
                         'provide --p-slope or --p-curve, or set --auto-time-window.')
    candidates, weights = np.asarray(candidates), np.asarray(weights)
    slope = _weighted_quantile(candidates, weights, 0.5)
    mad = _weighted_quantile(np.abs(candidates - slope), weights, 0.5)
    return slope, {'source': 'preliminary RSNet P prediction; dominant linear slope',
                   'slope_samples_per_trace': slope,
                   'weighted_mad_samples_per_trace': mad,
                   'weighted_q10': _weighted_quantile(candidates, weights, 0.1),
                   'weighted_q90': _weighted_quantile(candidates, weights, 0.9),
                   'accepted_windows': len(candidates),
                   'median_correlation': float(np.median(correlations)),
                   'trace_gap': gap, 'max_abs_slope_search': max_slope,
                   'time_window_samples': list(time_window) if time_window else [0, p_wave.shape[0]],
                   'limitation': 'Model-guided estimate, not a verified P pick; a curved or '
                                 'multi-dip P field needs manual picks/local processing.'}
