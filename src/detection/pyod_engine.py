"""
Multivariate anomaly detection engine for lip biting and oral micro-expressions
using PyOD empirical/copula probability estimators (ECOD / COPOD).
"""

from typing import List, Optional
import numpy as np
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD

from src.data.analyzer import FeatureIndex, FEATURE_NAMES, CATEGORICAL_INDICES
from src.utils.logging_utils import setup_logger

logger = setup_logger("PyODEngine")


class LipBitingDetector:
    """
    Multivariate anomaly estimator targeting lip biting, pressing, and tremor patterns.
    
    Ingests feature streams (e.g., anatomical lip ratios, mouth press blendshapes and velocity derivatives) 
    and calculates localized tail probabilities using non-parametric estimators (ECOD or COPOD).
    """

    DEFAULT_FEATURE_INDICES = [
        FeatureIndex.HORIZONTAL_LIP_APERTURE,
        FeatureIndex.VERTICAL_LIP_APERTURE,
        FeatureIndex.MOUTH_PRESS_LEFT,
        FeatureIndex.MOUTH_PRESS_RIGHT,
    ]

    def __init__(
        self,
        method: str = "ecod",
        contamination: float = 0.05,
        selected_features: Optional[List[int]] = None
    ):
        """
        Parameters:
            method : str
                PyOD algorithm model type: 'ecod' (default) or 'copod'.
            contamination : float
                Expected anomaly ratio in data stream (default 0.05).
            selected_features : Optional[List[int]]
                List of FeatureIndex integers to feed into the model. If None, defaults to 
                lip apertures and mouth press features.
        """
        self.method = method.lower()
        self.contamination = contamination
        self.selected_indices = selected_features or self.DEFAULT_FEATURE_INDICES

        if self.method == "ecod": # for simple tail probability estimation and fast inference
            self.model = ECOD(contamination=self.contamination) 
        elif self.method == "copod": # for copula-based tail probability estimation and better handling of correlated features
            self.model = COPOD(contamination=self.contamination)
        else:
            raise ValueError(f"Unsupported PyOD method: {self.method}. Choose 'ecod' or 'copod'.")

        self.is_fitted = False


    def _prepare_feature_matrix(
        self,
        feature_matrix: np.ndarray,
        velocity_matrix: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Extracts selected numeric indices and appends optional velocity features.
        Handles missing values (NaN) via localized linear interpolation / forward fill.

        Parameters:
            feature_matrix : np.ndarray
                Full video metric matrix (N, F).
            velocity_matrix : Optional[np.ndarray]
                First derivative matrix (N, K).

        Returns:
            np.ndarray
                Prepared matrix of shape (N, M) with selected features, optional velocities and no missing values.
        """
        # Slice selected feature indices
        X = feature_matrix[:, self.selected_indices].astype(np.float64)

        # Concatenate velocity streams if provided (e.g., lip aperture velocities)
        if velocity_matrix is not None:
            vel_indices = [
                i for i in self.selected_indices 
                if i in [FeatureIndex.HORIZONTAL_LIP_APERTURE, FeatureIndex.VERTICAL_LIP_APERTURE]
            ]
            if len(vel_indices) > 0:
                # Find matching column indices in numeric velocity array
                numeric_indices = [i for i in range(len(FEATURE_NAMES)) if i not in CATEGORICAL_INDICES]
                vel_cols = [numeric_indices.index(idx) for idx in vel_indices if idx in numeric_indices]
                if vel_cols:
                    X_vel = velocity_matrix[:, vel_cols].astype(np.float64)
                    X = np.hstack([X, X_vel])

        # Fill NaNs across time axis
        for col_idx in range(X.shape[1]):
            col = X[:, col_idx]
            nans = np.isnan(col)
            if np.all(nans):
                X[:, col_idx] = 0.0
            elif np.any(nans):
                # Interpolate missing tracking values
                x_axis = np.arange(len(col))
                X[:, col_idx] = np.interp(x_axis, x_axis[~nans], col[~nans])

        return X


    def fit(
        self,
        feature_matrix: np.ndarray,
        velocity_matrix: Optional[np.ndarray] = None
    ) -> "LipBitingDetector":
        """
        Fits the underlying PyOD multivariate estimator on reference video frames.

        Parameters:
            feature_matrix : np.ndarray
                Full video metric matrix (N, F).
            velocity_matrix : Optional[np.ndarray]
                First derivative matrix (N, K).

        Returns:
            LipBitingDetector
                Fitted instance reference.
        """
        X = self._prepare_feature_matrix(feature_matrix, velocity_matrix)
        if X.shape[0] == 0:
            logger.warning("Empty matrix provided to LipBitingDetector. Skipping fit.")
            return self

        logger.info(f"Fitting PyOD [{self.method.upper()}] model on matrix shape {X.shape}...")
        self.model.fit(X)
        self.is_fitted = True
        return self


    def predict_scores(
        self,
        feature_matrix: np.ndarray,
        velocity_matrix: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Computes continuous raw lip biting anomaly scores and calibrated probabilities [0.0 - 1.0].

        Parameters:
            feature_matrix : np.ndarray
                Target metric matrix across time (N, F).
            velocity_matrix : Optional[np.ndarray]
                Target velocity matrix across time (N, K).

        Returns:
            np.ndarray
                Normalized anomaly scores scaled to range [0.0, 1.0] across frames.
        """
        X = self._prepare_feature_matrix(feature_matrix, velocity_matrix)
        num_frames = X.shape[0]

        if num_frames == 0:
            return np.array([], dtype=np.float32)

        if not self.is_fitted:
            logger.info("Detector not pre-fitted. Executing fit_predict pass...")
            self.fit(feature_matrix, velocity_matrix)

        # Retrieve raw outlier decision scores
        raw_scores = self.model.decision_function(X)

        # Min-max scale decision scores into normalized probability stream [0, 1]
        s_min, s_max = np.min(raw_scores), np.max(raw_scores)
        if s_max - s_min > 1e-6:
            normalized_scores = (raw_scores - s_min) / (s_max - s_min)
        else:
            normalized_scores = np.zeros_like(raw_scores, dtype=np.float32)

        return normalized_scores.astype(np.float32)