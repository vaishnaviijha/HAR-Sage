"""Feature extraction shared by the UCI-HAR live model and browser sensor input.

This is a compact, project-specific feature set. It is NOT the official 561-feature
UCI-HAR feature extractor. The live model is trained separately on UCI-HAR's
9-channel, 128-sample inertial windows using these same features.
"""
from __future__ import annotations
import numpy as np

CHANNELS = [
    'total_acc_x', 'total_acc_y', 'total_acc_z',
    'body_acc_x', 'body_acc_y', 'body_acc_z',
    'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
]
STAT_NAMES = [
    'mean', 'std', 'min', 'max', 'median', 'rms',
    'abs_mean', 'iqr', 'mean_abs_diff', 'zero_cross_rate', 'energy',
]


def _stats(x: np.ndarray) -> list[float]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size < 2 or not np.isfinite(x).all():
        raise ValueError('Each sensor channel must contain at least two finite readings.')
    q25, q75 = np.percentile(x, [25, 75])
    centered = x - np.mean(x)
    crossings = np.count_nonzero((x[:-1] * x[1:]) < 0) / (x.size - 1)
    return [
        float(np.mean(x)),
        float(np.std(x)),
        float(np.min(x)),
        float(np.max(x)),
        float(np.median(x)),
        float(np.sqrt(np.mean(x * x))),
        float(np.mean(np.abs(x))),
        float(q75 - q25),
        float(np.mean(np.abs(np.diff(x)))),
        float(crossings),
        float(np.mean(centered * centered)),
    ]


def feature_names() -> list[str]:
    names = []
    for channel in CHANNELS + ['total_acc_magnitude', 'body_acc_magnitude', 'body_gyro_magnitude']:
        names.extend(f'{channel}_{stat}' for stat in STAT_NAMES)
    return names


def extract_window_features(channels: dict[str, object]) -> np.ndarray:
    """Return shape (1, 132) from nine channels, each with 128 window readings."""
    missing = [name for name in CHANNELS if name not in channels]
    if missing:
        raise ValueError('Missing sensor channels: ' + ', '.join(missing))
    arrays = {name: np.asarray(channels[name], dtype=np.float64).reshape(-1) for name in CHANNELS}
    lengths = {len(v) for v in arrays.values()}
    if len(lengths) != 1:
        raise ValueError('All nine sensor channels must have the same number of readings.')
    if next(iter(lengths)) < 64:
        raise ValueError('At least 64 sensor readings are required. Please capture another window.')
    for name, values in arrays.items():
        if not np.isfinite(values).all():
            raise ValueError(f'Sensor channel {name} contains invalid values.')
    arrays['total_acc_magnitude'] = np.sqrt(sum(arrays[f'total_acc_{axis}'] ** 2 for axis in 'xyz'))
    arrays['body_acc_magnitude'] = np.sqrt(sum(arrays[f'body_acc_{axis}'] ** 2 for axis in 'xyz'))
    arrays['body_gyro_magnitude'] = np.sqrt(sum(arrays[f'body_gyro_{axis}'] ** 2 for axis in 'xyz'))
    values = []
    for name in CHANNELS + ['total_acc_magnitude', 'body_acc_magnitude', 'body_gyro_magnitude']:
        values.extend(_stats(arrays[name]))
    return np.asarray(values, dtype=np.float32).reshape(1, -1)


def extract_matrix_features(raw_by_channel: dict[str, np.ndarray]) -> np.ndarray:
    """Extract features from a dict of (n_windows, n_samples) UCI inertial arrays."""
    n_rows = raw_by_channel[CHANNELS[0]].shape[0]
    result = np.empty((n_rows, len(feature_names())), dtype=np.float32)
    for i in range(n_rows):
        one = {name: raw_by_channel[name][i] for name in CHANNELS}
        result[i] = extract_window_features(one)[0]
    return result
