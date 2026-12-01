"""
Calculates baseline stats and calibrates subject features.
"""

from typing import Dict, Tuple
import numpy as np


def find_quietest_window(
    velocity_matrix: np.ndarray, 
    window_frames: int = 90
) -> Tuple[int, int]:
    """
    Finds the frame range with the lowest overall kinetic activity.

    Parameters:
        velocity_matrix : np.ndarray
            Array of shape (N, K) containing motion velocities across frames.
        window_frames : int
            Window duration in frames (default 90 frames ~ 3 seconds at 30 fps).

    Returns:
        Tuple[int, int]
            Start and end frame indices corresponding to the quietest window.
    """
    num_frames = velocity_matrix.shape[0]
    if num_frames <= window_frames:
        return 0, num_frames

    # Compute total kinetic magnitude per frame, ignoring NaNs
    valid_velocities = np.nan_to_num(velocity_matrix, nan=0.0)
    frame_magnitudes = np.linalg.norm(valid_velocities, axis=1)

    # Moving sum using cumulative sum
    cumsum = np.cumsum(np.insert(frame_magnitudes, 0, 0))
    window_sums = cumsum[window_frames:] - cumsum[:-window_frames]

    min_idx = int(np.argmin(window_sums))
    return min_idx, min_idx + window_frames


def compute_baseline_statistics(
    feature_matrix: np.ndarray,
    start_frame: int,
    end_frame: int,
    feature_names: list[str]
) -> Dict[str, Dict[str, float]]:
    """
    Computes per-feature mean and std statistics from a quiet baseline window.

    Parameters:
        feature_matrix : np.ndarray
            Feature matrix of shape (N, F).
        start_frame : int
            Start frame index of the quiet baseline.
        end_frame : int
            End frame index of the quiet baseline.
        feature_names : list[str]
            List of feature column names.

    Returns:
        Dict[str, Dict[str, float]]
            Dictionary mapping feature names to their baseline 'mean' and 'std'.
    """
    window_data = feature_matrix[start_frame:end_frame]
    stats = {}

    for idx, name in enumerate(feature_names):
        col = window_data[:, idx]
        valid_vals = col[~np.isnan(col)]

        if valid_vals.size > 0:
            mean_val = float(np.mean(valid_vals))
            std_val = float(np.std(valid_vals))
            std_val = max(std_val, 1e-6)
        else:
            mean_val = 0.0
            std_val = 1.0

        stats[name] = {"mean": mean_val, "std": std_val}

    return stats


def apply_zscore_normalization(
    feature_array: np.ndarray,
    baseline_mean: float,
    baseline_std: float
) -> np.ndarray:
    """
    Applies per-feature z-score normalization using calculated baseline parameters.

    Parameters:
        feature_array : np.ndarray
            1D feature vector across time.
        baseline_mean : float
            Mean value from the calibrated quiet window.
        baseline_std : float
            Standard deviation from the calibrated quiet window.

    Returns:
        np.ndarray
            Normalized Z-score vector.
    """
    clean_array = np.nan_to_num(feature_array, nan=baseline_mean)
    return (clean_array - baseline_mean) / baseline_std