import numpy as np
import cv2
from typing import Optional, Tuple, Union

from src.data.extractor import FaceAnalysisResult, FaceMeshTopology, get_pixel_coords

def compute_nose_length(
        target: Union[FaceAnalysisResult, np.ndarray], 
        shape: Tuple[int, ...]
    ) -> Optional[float]:
    """Computes the length of the nose based on the detected landmarks."""
    landmarks_np = target.landmarks_np if isinstance(target, FaceAnalysisResult) else target
    if landmarks_np is None: 
        return None

    pixel_pts = get_pixel_coords(landmarks_np, indices=[1, 152], shape=shape)
    if pixel_pts is None or len(pixel_pts) < 2: 
        return None

    nose_tip, nose_base = pixel_pts[0], pixel_pts[1]
    nose_length = np.linalg.norm(nose_tip - nose_base)
    return float(nose_length)


def compute_lip_aperture(
        target: Union[FaceAnalysisResult, np.ndarray], 
        shape: Tuple[int, ...],
        nose_length: Optional[float] = None
    ) -> tuple[Optional[float], Optional[float]]:
    """Computes the ratio of the distance between the upper and lower lips to the distance between the eyes."""
    landmarks_np = target.landmarks_np if isinstance(target, FaceAnalysisResult) else target
    if landmarks_np is None or nose_length <= 0: 
        return None, None

    if nose_length is None or nose_length <= 0:
        nose_length = compute_nose_length(landmarks_np, shape)
        if nose_length is None or nose_length <= 0: 
            return None, None

    pixel_pts = get_pixel_coords(landmarks_np, indices=[0, 17, 78, 308], shape=shape)
    upper_lip, lower_lip, left_mouth_corner, right_mouth_corner = pixel_pts

    horizontal_lip_aperture = np.linalg.norm(left_mouth_corner - right_mouth_corner) / nose_length
    vertical_lip_aperture = np.linalg.norm(upper_lip - lower_lip) / nose_length

    return float(horizontal_lip_aperture), float(vertical_lip_aperture)


def normalize_pitch(pitch: float) -> float:
    """Normalize the pitch angle to be within the range of [-90, 90]."""
    if pitch > 180: 
        pitch -= 360 # Map the pitch angle to the range [-180, 180]
    pitch = -pitch # Invert the pitch angle for intuitive up/down movement
    if pitch < -90: 
        pitch = -(180 + pitch) # Ensure that the pitch is within the range of [-90, 90]
    elif pitch > 90: 
        pitch = 180 - pitch
    pitch = -pitch
    return pitch


def compute_head_pose(
        target: Union[FaceAnalysisResult, np.ndarray], 
        shape: Tuple[int, ...]
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Estimates the head pose based on the detected landmarks."""
    landmarks_np = target.landmarks_np if isinstance(target, FaceAnalysisResult) else target
    if landmarks_np is None: 
        return None, None, None

    # 3D canonical model points of the face (nose tip, chin, eyes, mouth corners)
    face3Dmodel = np.array([
        (0.0, 0.0, 0.0),  # Nose tip
        (0.0, -330.0, -65.0),  # Chin
        (-225.0, 170.0, -135.0),  # Left eye left corner
        (225.0, 170.0, -135.0),  # Right eye right corne
        (-150.0, -150.0, -125.0),  # Left Mouth corner
        (150.0, -150.0, -125.0)  # Right mouth corner
    ],dtype=np.float64)

    h, w = shape[:2]
    focal_length = float(w)  # Approximate focal length based on image width
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype=np.float64
    )

    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion
    landmark_nums = [
        1, # Nose tip
        152, # Chin
        33, # Left eye left corner
        263, # Right eye right corner
        61, # Left mouth corner
        291  # Right mouth corner
    ]
    image_points = get_pixel_coords(landmarks_np, indices=landmark_nums, shape=shape)

    if image_points is None or image_points.shape != (6, 2): 
        return None, None, None
    image_points = np.ascontiguousarray(image_points, dtype=np.float64)

    success, rotation_vector, translation_vector = cv2.solvePnP(
        face3Dmodel, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if not success: 
        return None, None, None
    
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection_matrix = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)

    pitch, yaw, roll = euler_angles.flatten()[:3]
    pitch = normalize_pitch(pitch)

    return float(pitch), float(yaw), float(roll)


def compute_eye_angle(
        target: Union[FaceAnalysisResult, np.ndarray], 
        shape: Tuple[int, ...], 
        left: bool = True
    ) -> Tuple[Optional[float], Optional[str], Optional[float]]:
    """Computes the angle and direction of the eye based on the detected landmarks."""
    landmarks_np = target.landmarks_np if isinstance(target, FaceAnalysisResult) else target
    if landmarks_np is None: 
        return None, None, None

    if left:
        iris_indices = FaceMeshTopology.get_landmark_indices("left_iris")
        corners_indices = [362, 263]
        lids_indices = [386, 374]
    else:
        iris_indices = FaceMeshTopology.get_landmark_indices("right_iris")
        corners_indices = [33, 133]
        lids_indices = [159, 145]

    iris_pts = get_pixel_coords(landmarks_np, indices=iris_indices, shape=shape)
    corners = get_pixel_coords(landmarks_np, indices=corners_indices, shape=shape)
    lids = get_pixel_coords(landmarks_np, indices=lids_indices, shape=shape)
    if iris_pts is None or corners is None or lids is None: 
        return None, None, None

    iris_center, _ = cv2.minEnclosingCircle(iris_pts.astype(np.float32))
    iris_center = np.array(iris_center)

    eye_center = np.array([
        (corners[0][0] + corners[1][0]) / 2.0, 
        (lids[0][1] + lids[1][1]) / 2.0
    ])

    direction_vect = iris_center - eye_center
    dist_to_center = np.linalg.norm(direction_vect)
    eye_width = np.linalg.norm(corners[0] - corners[1])
    normalized_dist = dist_to_center / eye_width if eye_width > 0 else 0.0

    angle = np.arctan2(direction_vect[1], direction_vect[0]) * 180 / np.pi 
 
    if normalized_dist < 0.1: 
        direction = "center"
    elif -45 <= angle <= 45: 
        direction = "right"
    elif 45 < angle < 135: 
        direction = "up"
    elif angle > 135 or angle < -135: 
        direction = "left"
    else: 
        direction = "down"

    return float(-angle), direction, float(normalized_dist)
