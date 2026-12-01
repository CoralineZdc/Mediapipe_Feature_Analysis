"""
Temporal motion vector engine using a 2-state Hidden Markov Model (HMM)
to detect freezing and dissociative behavioral states.
"""

import numpy as np
from hmmlearn.hmm import GaussianHMM

from src.utils.logging_utils import setup_logger

logger = setup_logger("TemporalEngine")


class FreezingDissociationDetector:
    """
    Two-state Hidden Markov Model (HMM) detector designed to recognize
    motion freezing (dissociation state) versus active movement regimes.
    """

    def __init__(
        self,
        n_components: int = 2,
        covariance_type: str = "diag",
        random_state: int = 42,
        velocity_threshold_percentile: float = 20.0
    ):
        """
        Parameters:
            n_components : int
                Number of hidden states (default 2: Active vs. Freeze state).
            covariance_type : str
                HMM covariance matrix structure ('diag', 'full', 'spherical').
            random_state : int
                Seed for deterministic initialization.
            velocity_threshold_percentile : float
                Percentile cutoff used to identify the lower-motion 'Freeze' state.
        """
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.velocity_threshold_percentile = velocity_threshold_percentile

        self.model = GaussianHMM(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            n_iter=100,
            random_state=self.random_state
        )

        self.is_fitted = False
        self.freeze_state_index = 0  # Dynamically assigned after fit

    def _extract_kinetic_magnitude(self, velocity_matrix: np.ndarray) -> np.ndarray:
        """
        Computes the frame-wise scalar kinetic magnitude from 1st-derivative vectors.
        """
        clean_vel = np.nan_to_num(velocity_matrix, nan=0.0)
        magnitudes = np.linalg.norm(clean_vel, axis=1, keepdims=True)
        return magnitudes

    def fit(self, velocity_matrix: np.ndarray) -> "FreezingDissociationDetector":
        """
        Fits the 2-state Gaussian HMM on kinetic motion vectors.

        Parameters:
            velocity_matrix : np.ndarray
                Matrix of velocity derivatives across time of shape (N, K).

        Returns:
            FreezingDissociationDetector
                Fitted instance reference.
        """
        X = self._extract_kinetic_magnitude(velocity_matrix)
        if X.shape[0] < self.n_components * 5:
            logger.warning("Insufficient frames to train HMM model. Skipping fit.")
            return self

        logger.info(f"Fitting {self.n_components}-State Gaussian HMM on kinetic stream (shape {X.shape})...")
        self.model.fit(X)
        self.is_fitted = True

        # Identify which state corresponds to 'Freeze' (the one with lower mean kinetic energy)
        means = self.model.means_.flatten()
        self.freeze_state_index = int(np.argmin(means))
        logger.debug(f"HMM State Means: {means}. Identified Freeze State Index: {self.freeze_state_index}")

        return self

    def predict_dissociation_score(self, velocity_matrix: np.ndarray) -> np.ndarray:
        """
        Computes continuous posterior probability [0.0 - 1.0] of being in the Freeze State.

        Parameters;
            velocity_matrix : np.ndarray
                Matrix of 1st-derivative velocities of shape (N, K).

        Returns:
            np.ndarray
                Dissociation/Freeze probability stream across frames.
        """
        X = self._extract_kinetic_magnitude(velocity_matrix)
        num_frames = X.shape[0]

        if num_frames == 0:
            return np.array([], dtype=np.float32)

        if not self.is_fitted:
            logger.info("HMM Detector not pre-fitted. Executing fit pass...")
            self.fit(velocity_matrix)

        # Compute posterior state probabilities P(State_i | Data)
        try:
            posterior_probs = self.model.predict_proba(X)
            freeze_probs = posterior_probs[:, self.freeze_state_index]
        except Exception as e:
            logger.error(f"HMM inference failed with error: {e}. Falling back to inverse-magnitude proxy.")
            # Fallback heuristic: low kinetic velocity = high dissociation probability
            mag = X.flatten()
            norm_mag = (mag - np.min(mag)) / (np.ptp(mag) + 1e-6)
            freeze_probs = 1.0 - norm_mag

        return freeze_probs.astype(np.float32)