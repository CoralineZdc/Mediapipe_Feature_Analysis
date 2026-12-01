import os
import sys
import contextlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any, Dict, Union
import itertools
from pathlib import Path

# Suppress verbose C++ logging from TensorFlow / MediaPipe
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

import mediapipe as mp
from absl import logging as absl_logging
import cv2
import numpy as np

absl_logging.set_verbosity(absl_logging.ERROR)
absl_logging.set_stderrthreshold("error")


@contextlib.contextmanager
def suppress_stderr():
    stderr_fd = sys.stderr.fileno()
    saved_stderr_fd = os.dup(stderr_fd)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"

class FaceMeshTopology:
    """Registry for MediaPipe FaceMesh landmark connection pairs and index lookup."""

    LIPS: Tuple[Tuple[int, int], ...] = (
        (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314),
        (314, 405), (405, 321), (321, 375), (375, 291), (61, 185), (185, 40),
        (40, 39), (39, 37), (37, 0), (0, 267), (267, 269), (269, 270),
        (270, 409), (409, 291)
    )
    LEFT_EYE: Tuple[Tuple[int, int], ...] = (
        (33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154),
        (154, 155), (155, 133), (33, 246), (246, 161), (161, 160), (160, 159),
        (159, 158), (158, 157), (157, 173), (173, 133)
    )
    RIGHT_EYE: Tuple[Tuple[int, int], ...] = (
        (362, 382), (382, 381), (381, 380), (380, 374), (374, 373), (373, 390),
        (390, 249), (249, 263), (362, 398), (398, 384), (384, 385), (385, 386),
        (386, 387), (387, 388), (388, 466), (466, 263)
    )
    LEFT_IRIS: Tuple[Tuple[int, int], ...] = (
        (474, 475), (475, 476), (476, 477), (477, 474)
    )
    RIGHT_IRIS: Tuple[Tuple[int, int], ...] = (
        (469, 470), (470, 471), (471, 472), (472, 469)
    )

    _REGISTRY = {
        "LIPS": LIPS,
        "LEFT_EYE": LEFT_EYE,
        "RIGHT_EYE": RIGHT_EYE,
        "LEFT_IRIS": LEFT_IRIS,
        "RIGHT_IRIS": RIGHT_IRIS,
    }

    @classmethod
    def get_landmark_indices(cls, landmark_name: str) -> List[int]:
        """Extract unique landmark point indices for a given facial feature region."""
        name_key = landmark_name.upper()
        if name_key not in cls._REGISTRY:
            valid_keys = ", ".join(cls._REGISTRY.keys())
            raise ValueError(f"Invalid landmark region '{landmark_name}'. Choose from: {valid_keys}")
        return sorted(list(set(itertools.chain(*cls._REGISTRY[name_key]))))

    

@dataclass(frozen=True)
class FaceAnalysisResult:
    """Immutable data carrier for face extraction inference outputs."""

    landmarks: Optional[List[Any]] = None
    landmarks_np: Optional[np.ndarray] = None  # Shape: (478, 3) normalized float array
    blendshapes: Dict[str, float] = field(default_factory=dict)

    @property
    def has_face(self) -> bool:
        """True if a valid face was detected and landmarks extracted."""
        return self.landmarks_np is not None

    def get_pixel_coords(self, indices: Union[List[int], Tuple[int, ...]], shape: Tuple[int, ...]) -> np.ndarray:
        """Fast vectorized conversion from normalized coordinates to pixel (x, y) coordinates.
        
        Args:
            indices: List/tuple of landmark indices to extract.
            shape: Image shape (height, width, ...).
            
        Returns:
            np.ndarray: Integer matrix of shape (len(indices), 2) with (pixel_x, pixel_y).
        """
        if not self.has_face:
            raise ValueError("Cannot extract pixel coordinates: No face detected in analysis result.")
        
        h, w = shape[:2]
        selected = self.landmarks_np[indices, :2]
        pixel_coords = selected * np.array([w, h], dtype=np.float32)
        return np.round(pixel_coords).astype(np.int32)

    

class FaceLandmarkerDetector:
    """Reusable detector that runs inference once per image/frame."""
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"MediaPipe model not found at {model_path}. Please ensure the model file exists.")

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True
        )
        with suppress_stderr():
            self.landmarker = FaceLandmarker.create_from_options(options)


    def process(self, image_rgb: np.ndarray) -> FaceAnalysisResult:
        """Single inference pass yielding both landmarks and blendshapes."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        with suppress_stderr():
            results = self.landmarker.detect(mp_image)

        if not results.face_landmarks:
            return FaceAnalysisResult(landmarks=None, landmarks_np=None, blendshapes={})

        raw_landmarks = results.face_landmarks[0]
        landmarks_np = np.array([[lm.x, lm.y, lm.z] for lm in raw_landmarks], dtype=np.float32) # Convert landmarks to a pre-allocated numpy array [N, 3] for fast vectorized math
        blendshapes = {bs.category_name: bs.score for bs in results.face_blendshapes[0].categories} if results.face_blendshapes else {} # Extract blendshapes into a dictionnary

        return FaceAnalysisResult(landmarks=raw_landmarks, landmarks_np=landmarks_np, blendshapes=blendshapes)


    def close(self) -> None:
        """Explicitly release underlying MediaPipe landmarker resources."""
        landmarker = getattr(self, "landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self.landmarker = None


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


    def __del__(self):
        self.close()



# Singleton detector instance for simple script runs
_GLOBAL_DETECTOR: Optional[FaceLandmarkerDetector] = None

def get_global_detector() -> FaceLandmarkerDetector:
    global _GLOBAL_DETECTOR
    if _GLOBAL_DETECTOR is None:
        _GLOBAL_DETECTOR = FaceLandmarkerDetector()
    return _GLOBAL_DETECTOR


# Global I/O and Utility Functions
def read_image(image_path: Union[str, Path]) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def get_pixel_coords(landmarks_np: np.ndarray, indices: list[int], shape: tuple[int, ...]) -> np.ndarray:
    """Fast vectorized conversion from normalized coords to pixel coords."""
    h, w = shape[:2]
    selected = landmarks_np[indices, :2]
    pixel_coords = selected * np.array([w, h], dtype=np.float32)
    return pixel_coords.astype(np.int32)


def get_landmark_index(landmark_name: str) -> list[int]:
    """Convenience alias for FaceMeshTopology.get_landmark_indices."""
    return FaceMeshTopology.get_landmark_indices(landmark_name)