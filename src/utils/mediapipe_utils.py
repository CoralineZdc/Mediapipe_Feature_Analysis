import os
import sys
import contextlib
from typing import Optional, NamedTuple
import itertools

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


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

FACEMESH_LIPS = [(61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314), (314, 405), (405, 321), (321, 375), (375, 291), (61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267), (267, 269), (269, 270), (270, 409), (409, 291)]
FACEMESH_LEFT_EYE = [(33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154), (154, 155), (155, 133), (33, 246), (246, 161), (161, 160), (160, 159), (159, 158), (158, 157), (157, 173), (173, 133)]
FACEMESH_RIGHT_EYE = [(362, 382), (382, 381), (381, 380), (380, 374), (374, 373), (373, 390), (390, 249), (249, 263), (362, 398), (398, 384), (384, 385), (385, 386), (386, 387), (387, 388), (388, 466), (466, 263)]
FACEMESH_LEFT_IRIS = [(474, 475), (475, 476), (476, 477), (477, 474)]
FACEMESH_RIGHT_IRIS = [(469, 470), (470, 471), (471, 472), (472, 469)]


class FaceAnalysisResult(NamedTuple):
    landmarks: Optional[list]
    landmarks_np: Optional[np.ndarray]  # Shape (478, 3) normalized float array
    blendshapes: dict[str, float]


class FaceLandmarkerDetector:
    """Reusable detector that runs inference once per image/frame."""
    def __init__(self, model_path: str = MODEL_PATH):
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
        
        # Convert landmarks to a pre-allocated numpy array [N, 3] for fast vectorized math
        landmarks_np = np.empty((len(raw_landmarks), 3), dtype=np.float32)
        for i, lm in enumerate(raw_landmarks):
            landmarks_np[i, 0] = lm.x
            landmarks_np[i, 1] = lm.y
            landmarks_np[i, 2] = lm.z

        # Extract blendshapes into a dict
        blendshapes = {}
        if results.face_blendshapes:
            for bs in results.face_blendshapes[0]:
                blendshapes[bs.category_name] = bs.score

        return FaceAnalysisResult(landmarks=raw_landmarks, landmarks_np=landmarks_np, blendshapes=blendshapes)


# Singleton detector instance for simple script runs
_GLOBAL_DETECTOR: Optional[FaceLandmarkerDetector] = None

def get_global_detector() -> FaceLandmarkerDetector:
    global _GLOBAL_DETECTOR
    if _GLOBAL_DETECTOR is None:
        _GLOBAL_DETECTOR = FaceLandmarkerDetector()
    return _GLOBAL_DETECTOR


def read_image(image_path: str) -> np.ndarray:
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
    landmark_name = landmark_name.upper()
    LANDMARKS = {
        "LIPS": FACEMESH_LIPS,
        "LEFT_EYE": FACEMESH_LEFT_EYE,
        "RIGHT_EYE": FACEMESH_RIGHT_EYE,
        "LEFT_IRIS": FACEMESH_LEFT_IRIS,
        "RIGHT_IRIS": FACEMESH_RIGHT_IRIS,
    }
    if landmark_name not in LANDMARKS:
        raise ValueError(f"Invalid landmark name: {landmark_name}")
    return list(set(itertools.chain(*LANDMARKS[landmark_name])))