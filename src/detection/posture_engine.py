"""
Posture and eye-gaze tracking engine for detecting head drop and looking down behaviors.
"""

from typing import Dict, Optional
import numpy as np

from src.data.analyzer import FeatureIndex
from src.utils.logging_utils import setup_logger

logger = setup_logger("PostureEngine")


class PostureGazeDetector:
    """
    Tracks head posture (pitch, yaw, roll) and eye gaze dynamics to generate
    a continuous 'Looking Down' anomaly score.
    """

    def __init__(
        self,
        gaze_distance_weight: float = 0.4,
        sigmoid_steepness: float = 1.0
    ) -> None:
        """
        Parameters: 
            gaze_distance_weight : float
                Weighting coefficient [0.0 - 1.0] for eye distance/gaze deflection vs head pitch.
            sigmoid_steepness : float
                Steepness factor controls transition speed of the sigmoidal score curve.
        """
        self.gaze_weight = gaze_distance_weight
        self.sigmoid_steepness = sigmoid_steepness


    def compute_looking_down_score(
        self,
        feature_matrix: np.ndarray,
        baseline_stats: Optional[Dict[str, Dict[str, float]]] = None
    ) -> np.ndarray:
        """
        Calculates continuous normalized 'Looking Down' scores across all video frames.

        Parameters:
            feature_matrix : np.ndarray
                Feature matrix of shape (N, F).
            baseline_stats : Optional[Dict[str, Dict[str, float]]]
                Baseline mean/std statistics from the quiet baseline calibration window.

        Returns:
            np.ndarray
                Normalized Looking Down scores in range [0.0, 1.0].
        """
        num_frames = feature_matrix.shape[0]
        if num_frames == 0:
            return np.array([], dtype=np.float32)

        # Extract pitch stream
        pitch = feature_matrix[:, FeatureIndex.PITCH].astype(np.float64)
        pitch_projected = np.cos(np.radians(pitch)) # Project pitch to account for head orientation

        # Extract eye gaze distance/angles
        left_eye_dist = feature_matrix[:, FeatureIndex.LEFT_EYE_DISTANCE].astype(np.float64)
        right_eye_dist = feature_matrix[:, FeatureIndex.RIGHT_EYE_DISTANCE].astype(np.float64)
        avg_eye_dist = np.nanmean(np.vstack([left_eye_dist, right_eye_dist]), axis=0)

        # Extract eye gaze angles
        left_eye_angle = feature_matrix[:, FeatureIndex.LEFT_EYE_ANGLE].astype(np.float64)
        right_eye_angle = feature_matrix[:, FeatureIndex.RIGHT_EYE_ANGLE].astype(np.float64)
        avg_eye_angle = np.nanmean(np.vstack([left_eye_angle, right_eye_angle]), axis=0)

        # Compute vertical gaze component via sine of average eye angle
        avg_eye_sine = np.sin(np.radians(avg_eye_angle))
        avg_vertical_gaze = avg_eye_dist * avg_eye_sine


        # Handle NaNs via linear interpolation
        x_axis = np.arange(num_frames)
        for arr in [pitch, avg_vertical_gaze]:
            nans = np.isnan(arr)
            if np.all(nans):
                arr.fill(0.0)
            elif np.any(nans):
                arr[nans] = np.interp(x_axis[nans], x_axis[~nans], arr[~nans])

        # Normalize via quiet window baseline if provided
        if baseline_stats and "pitch" in baseline_stats:
            p_mean = baseline_stats["pitch"]["mean"]
            p_mean_projected = np.cos(np.radians(p_mean))
            p_std = baseline_stats["pitch"]["std"]
            p_std_projected = np.cos(np.radians(p_std))
            pitch_dev_projected = pitch_projected - p_mean_projected
        else:
            pitch_dev_projected = pitch_projected - np.mean(pitch_projected)
            p_std_projected = np.std(pitch_dev_projected) if np.std(pitch_dev_projected) > 0 else 1.0

        if baseline_stats and "left_eye_distance" in baseline_stats:
            eye_dist_mean = (baseline_stats["left_eye_distance"]["mean"] + baseline_stats["right_eye_distance"]["mean"]) / 2.0
            eye_std = (baseline_stats["left_eye_distance"]["std"] + baseline_stats["right_eye_distance"]["std"]) / 2.0
            eye_angle_mean = (baseline_stats["left_eye_angle"]["mean"] + baseline_stats["right_eye_angle"]["mean"]) / 2.0
            eye_mean = eye_dist_mean * np.sin(np.radians(eye_angle_mean))
            eye_dev = avg_vertical_gaze - eye_mean
        else:
            eye_dev = avg_vertical_gaze - np.mean(avg_vertical_gaze)
            eye_std = np.std(eye_dev) if np.std(eye_dev) > 0 else 1.0
            
        # Directional filtering: downward pitch i.e. positive pitch values indicate head drop
        head_term = pitch_dev_projected / p_std_projected
        eye_term = -eye_dev / eye_std

        # Combine pitch deflection and gaze downward offset
        combined_signal = (1.0 - self.gaze_weight) * head_term + self.gaze_weight * eye_term

        # Apply Sigmoidal activation to bound output to [0.0, 1.0]
        scores = 1.0 / (1.0 + np.exp(-self.sigmoid_steepness * combined_signal))

        return scores.astype(np.float32)