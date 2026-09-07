import os
import sys
import argparse
import numpy as np
import cv2
from typing import Optional

# Navigate Up 3 levels : data_study -> src -> Feature Analysis
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import src.utils.mediapipe_utils as mp_utils




def compute_nose_length(landmarks_np: np.ndarray, shape: tuple[int, ...]) -> Optional[float]:
    """Computes the length of the nose based on the detected landmarks."""
    if landmarks_np is None: return None
    pixel_pts = mp_utils.get_pixel_coords(landmarks_np, indices=[1, 152], shape=shape)
    nose_tip, nose_base = pixel_pts[0], pixel_pts[1]
    nose_length = np.linalg.norm(nose_tip - nose_base)
    return float(nose_length)




def compute_lip_aperture(landmarks_np: np.ndarray, nose_length: np.floating) -> tuple[Optional[float], Optional[float]]:
    """Computes the ratio of the distance between the upper and lower lips to the distance between the eyes."""
    if landmarks_np is None or nose_length <= 0: return None, None

    upper_lip, lower_lip, left_mouth_corner, right_mouth_corner = landmarks_np[[0, 17, 78, 308]]
    horizontal_lip_aperture = np.linalg.norm(left_mouth_corner - right_mouth_corner) / nose_length
    vertical_lip_aperture = np.linalg.norm(upper_lip - lower_lip) / nose_length
    return float(horizontal_lip_aperture), float(vertical_lip_aperture)


def normalize_pitch(pitch: float) -> float:
    """Normalize the pitch angle to be within the range of [-90, 90]."""
    # Map the pitch angle to the range [-180, 180]
    if pitch > 180:
        pitch -= 360

    # Invert the pitch angle for intuitive up/down movement
    pitch = -pitch

    # Ensure that the pitch is within the range of [-90, 90]
    if pitch < -90:
        pitch = -(180 + pitch)
    elif pitch > 90:
        pitch = 180 - pitch
        
    pitch = -pitch

    return pitch




def compute_head_pose(landmarks_np: np.ndarray, shape: tuple[int, ...]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Estimates the head pose based on the detected landmarks."""
    if landmarks_np is None: return None, None, None

    face3Dmodel = np.array([
        (0.0, 0.0, 0.0),  # Nose tip
        (0.0, -330.0, -65.0),  # Chin
        (-225.0, 170.0, -135.0),  # Left eye left corner
        (225.0, 170.0, -135.0),  # Right eye right corne
        (-150.0, -150.0, -125.0),  # Left Mouth corner
        (150.0, -150.0, -125.0)  # Right mouth corner
    ],dtype=np.float64)
    
    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion
    focal_length = shape[1]
    center = (shape[1] / 2, shape[0] / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype=np.float64
    )

    landmark_nums = [
        1, # Nose tip
        152, # Chin
        33, # Left eye left corner
        263, # Right eye right corner
        61, # Left mouth corner
        291  # Right mouth corner
    ]
    image_points = mp_utils.get_pixel_coords(landmarks_np, indices=landmark_nums, shape=shape)

    if image_points is None or image_points.shape != (6, 2): return None, None, None
    image_points = np.ascontiguousarray(image_points, dtype=np.float64)

    success, rotation_vector, translation_vector = cv2.solvePnP(face3Dmodel, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    
    if not success: return None, None, None
    
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection_matrix = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)

    pitch, yaw, roll = euler_angles.flatten()[:3]
    pitch = normalize_pitch(pitch)

    return float(pitch), float(yaw), float(roll)



def compute_eye_angle(landmarks_np: np.ndarray, shape: tuple[int, ...], left: bool = True) -> tuple[Optional[float], Optional[str], Optional[float]]:
    """Computes the angle and direction of the eye based on the detected landmarks."""
    if landmarks_np is None: return None, None, None

    if left:
        iris_indices = mp_utils.get_landmark_index("left_iris")
        corners_indices = [362, 263]
        lids_indices = [386, 374]
    else:
        iris_indices = mp_utils.get_landmark_index("right_iris")
        corners_indices = [33, 133]
        lids_indices = [159, 145]

    direction, angle = None, None
    iris_pts = mp_utils.get_pixel_coords(landmarks_np, indices=iris_indices, shape=shape)
    corners = mp_utils.get_pixel_coords(landmarks_np, indices=corners_indices, shape=shape)
    lids = mp_utils.get_pixel_coords(landmarks_np, indices=lids_indices, shape=shape)

    iris_center, _ = cv2.minEnclosingCircle(iris_pts.astype(np.float32))
    iris_center = np.array(iris_center)

    eye_center = np.array([
        (corners[0][0] + corners[1][0]) / 2, 
        (lids[0][1] + lids[1][1]) / 2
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


def main():
    """
    Main function to compute metrics for a given image.
    """
    args = build_parser()

    image_path = os.path.join(args.data_dir, f"{args.image_name}.jpg")
    print(f"Processing image: {image_path}")
    image = mp_utils.read_image(image_path)

    detector = mp_utils.get_global_detector()
    result = detector.process(image)

    if result.landmarks_np is None:
        print("No face detected in the image.")
        return

    nose_length = compute_nose_length(landmarks_np=result.landmarks_np, shape=image.shape)
    horizontal_lip_aperture, vertical_lip_aperture = compute_lip_aperture(landmarks_np=result.landmarks_np, nose_length=nose_length)
    pitch, yaw, roll = compute_head_pose(landmarks_np=result.landmarks_np, shape=image.shape)
    angle_left_eye, direction_left_eye, dist_to_eye_center_left = compute_eye_angle(landmarks_np=result.landmarks_np, shape=image.shape, left=True)
    angle_right_eye, direction_right_eye, dist_to_eye_center_right = compute_eye_angle(landmarks_np=result.landmarks_np, shape=image.shape, left=False)

    print(f"Horizontal Lip Aperture: {horizontal_lip_aperture}")
    print(f"Vertical Lip Aperture: {vertical_lip_aperture}")
    print(f"Mouth Press Left / Right: {result.blendshapes.get('mouthPressLeft', 0)*100:.2f}% / {result.blendshapes.get('mouthPressRight', 0)*100:.2f}%")
    print(f"Head Pose - Pitch: {pitch:.2f}°, Yaw: {yaw:.2f}°, Roll: {roll:.2f}°")
    print(f"Left Eye Angle: {angle_left_eye:5.2f}°, Direction: {direction_left_eye}, Distance: {dist_to_eye_center_left*100:.2f}%")
    print(f"Right Eye Angle: {angle_right_eye:5.2f}°, Direction: {direction_right_eye}, Distance: {dist_to_eye_center_right*100:.2f}%")


def build_parser():
    parser = argparse.ArgumentParser(description="Compute metrics for feature analysis.")
    parser.add_argument("--data_dir", type=str, default="../Data/Children", help="Path to the directory containing the images.")
    parser.add_argument("--image_name", type=str, required=True, help="Name of the image file (without extension) to process.")
    return parser.parse_args()


if __name__ == "__main__":
    main()