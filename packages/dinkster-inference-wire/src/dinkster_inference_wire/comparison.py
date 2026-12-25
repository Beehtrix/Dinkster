"""Full-precision comparisons shared by workflow nodes and attention captures."""

import math

import numpy as np


def _cosine(dot: float, left_square: float, right_square: float) -> float:
    if left_square == 0.0 and right_square == 0.0:
        return 1.0
    if left_square == 0.0 or right_square == 0.0:
        return 0.0
    return dot / math.sqrt(left_square * right_square)


def _ssim_windows(left: np.ndarray, right: np.ndarray) -> tuple[float, int]:
    if left.ndim != 3 or left.shape[2] not in (1, 2, 3, 4):
        raise ValueError("image quality capture must contain HWC frames")
    height, width, channels = left.shape
    # Split the two edge strips off the regular grid. No padding or dropped pixels.
    for axis, length in enumerate((height, width)):
        if length > 8 and length % 8:
            boundary = length - length % 8
            main, edge = np.split(left, [boundary], axis=axis)
            other, tail = np.split(right, [boundary], axis=axis)
            total, count = _ssim_windows(main, other)
            extra, n = _ssim_windows(edge, tail)
            return total + extra, count + n
    h, w = min(height, 8), min(width, 8)
    shape = (height // h, h, width // w, w, channels)
    left_windows = left.reshape(shape)
    right_windows = right.reshape(shape)
    left_mean = left_windows.mean(axis=(1, 3))
    right_mean = right_windows.mean(axis=(1, 3))
    left_centered = left_windows - left_mean[:, None, :, None, :]
    right_centered = right_windows - right_mean[:, None, :, None, :]
    left_variance = np.mean(left_centered * left_centered, axis=(1, 3))
    right_variance = np.mean(right_centered * right_centered, axis=(1, 3))
    covariance = np.mean(left_centered * right_centered, axis=(1, 3))
    c1 = 0.01**2
    c2 = 0.03**2
    values = ((2.0 * left_mean * right_mean + c1) * (2.0 * covariance + c2)) / (
        (left_mean * left_mean + right_mean * right_mean + c1)
        * (left_variance + right_variance + c2)
    )
    return float(values.sum(dtype=np.float64)), int(values.size)


def array_metrics(baseline: np.ndarray, candidate: np.ndarray, *, image: bool) -> dict[str, object]:
    """Compare matching arrays. NHWC SSIM weights each 8x8 or partial edge tile
    and each channel equally, including alpha. Unit peak, population variance.
    """
    if baseline.shape != candidate.shape:
        raise ValueError("captured array shapes differ")
    if baseline.ndim == 0 or baseline.size == 0:
        raise ValueError("captured arrays must not be empty")
    squared_sum = 0.0
    dot = left_square = right_square = absolute_sum = 0.0
    maximum = 0.0
    count = 0
    ssim_sum = 0.0
    ssim_count = 0
    minimum = [math.inf, math.inf]
    maximum_value = [-math.inf, -math.inf]
    for index in range(baseline.shape[0]):
        left = np.asarray(baseline[index], dtype=np.float64)
        right = np.asarray(candidate[index], dtype=np.float64)
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("captured arrays must contain only finite values")
        difference = np.abs(left - right)
        dot += float(np.sum(left * right, dtype=np.float64))
        left_square += float(np.sum(left * left, dtype=np.float64))
        right_square += float(np.sum(right * right, dtype=np.float64))
        absolute_sum += float(difference.sum(dtype=np.float64))
        maximum = max(maximum, float(difference.max(initial=0.0)))
        count += int(difference.size)
        minimum[0] = min(minimum[0], float(left.min()))
        minimum[1] = min(minimum[1], float(right.min()))
        maximum_value[0] = max(maximum_value[0], float(left.max()))
        maximum_value[1] = max(maximum_value[1], float(right.max()))
        if image:
            squared_sum += float(np.sum(difference * difference))
            frame_ssim, frame_count = _ssim_windows(left, right)
            ssim_sum += frame_ssim
            ssim_count += frame_count
    result: dict[str, object] = {
        "elements": count,
        "cosine_similarity": _cosine(dot, left_square, right_square),
        "mean_absolute_error": absolute_sum / count,
        "max_absolute_error": maximum,
        "baseline_range": [minimum[0], maximum_value[0]],
        "candidate_range": [minimum[1], maximum_value[1]],
    }
    if image:
        result["mean_squared_error"] = squared_sum / count
        result["ssim_8x8_data_range_1"] = ssim_sum / ssim_count
        result["ssim_values"] = ssim_count
    return result
