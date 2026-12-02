"""Overlap and divergence of counts measured on the same support."""

import numpy as np


def distribution_comparison(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError("Distribution comparisons require the same cells in both samples")
    if not left.sum() or not right.sum():
        return dict(jsd_bits=None, common_part=None)
    left, right = left / left.sum(), right / right.sum()
    mean = (left + right) / 2
    left_support, right_support = left > 0, right > 0
    divergence = (
        np.sum(left[left_support] * np.log2(left[left_support] / mean[left_support]))
        + np.sum(right[right_support] * np.log2(right[right_support] / mean[right_support]))
    ) / 2
    return dict(jsd_bits=float(max(0.0, divergence)), common_part=float(np.minimum(left, right).sum()))


def matching_shares(simulated, observed):
    simulated, observed = np.asarray(simulated, dtype=float), np.asarray(observed, dtype=float)
    if simulated.ndim != 1 or simulated.shape != observed.shape:
        raise ValueError("Comparisons require matching one-dimensional bins")
    if any(not np.isfinite(values).all() or (values < 0).any() for values in (simulated, observed)):
        raise ValueError("Observed and simulated bins must be finite and nonnegative")
    if not simulated.sum() or not observed.sum():
        return None
    return 100 * simulated / simulated.sum(), 100 * observed / observed.sum()


def grouped_share_errors(simulated, observed):
    """Describe agreement at the published bin boundaries, in percentage points."""
    shares = matching_shares(simulated, observed)
    if shares is None:
        return dict(mean_abs_share_error_pp=None, max_abs_cumulative_error_pp=None)
    delta = shares[0] - shares[1]
    return dict(mean_abs_share_error_pp=float(np.mean(np.abs(delta))),
                max_abs_cumulative_error_pp=float(np.max(np.abs(np.cumsum(delta)))))


def hourly_share_fit(simulated, observed):
    """Compare two complete daily profiles without treating hours as replicates."""
    shares = matching_shares(simulated, observed)
    if shares is None:
        return None
    predicted, reference = shares
    if len(predicted) != 24:
        raise ValueError("Hourly comparisons require a complete 24-hour day")
    delta = predicted - reference
    return {
        "pearson_r": (float(np.corrcoef(predicted, reference)[0, 1])
                      if predicted.std() > 0 and reference.std() > 0 else None),
        "mean_abs_hourly_error_pp": float(np.mean(np.abs(delta))),
        "root_mean_squared_hourly_error_pp": float(np.sqrt(np.mean(delta ** 2))),
        "simulated_peak_hour": int(predicted.argmax()),
        "observed_peak_hour": int(reference.argmax()),
        "simulated_00_to_06_share_percent": float(predicted[:6].sum()),
        "observed_00_to_06_share_percent": float(reference[:6].sum()),
    }
