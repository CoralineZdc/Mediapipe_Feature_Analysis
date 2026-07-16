import os
import sys
import argparse
import numpy as np
import cv2

# Navigate Up 3 levels : data_study -> src -> Feature Analysis
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path and os.path.exists(os.path.join(project_root, "Feature_Analysis")):
    sys.path.insert(0, project_root)

import Feature_Analysis.src.utils.mediapipe_utils as mp_utils


def compute_nose_length(facemesh, shape = None, pixel_coords: bool = True):
    """Computes the length of the nose based on the detected landmarks."""
    if not facemesh: return None
    if pixel_coords and shape is not None:
        nose_tip, nose_base = mp_utils.facemesh_to_pixel_coordinates(facemesh, landmark_nums=[1, 168], shape=shape)
    else:
        nose_tip, nose_base = mp_utils.facemesh_to_array(facemesh, landmark_nums=[1, 168])
    nose_length = np.linalg.norm(nose_tip - nose_base)
    return nose_length


def compute_lip_aperture(facemesh, nose_length):
    """Computes the ratio of the distance between the upper and lower lips to the distance between the eyes."""
    if not facemesh: return None, None

    upper_lip, lower_lip, left_mouth_corner, right_mouth_corner = mp_utils.facemesh_to_array(facemesh, landmark_nums=[0, 17, 78, 308])
    horizontal_lip_aperture = np.linalg.norm(left_mouth_corner - right_mouth_corner) / nose_length
    vertical_lip_aperture = np.linalg.norm(upper_lip - lower_lip) / nose_length
    return horizontal_lip_aperture, vertical_lip_aperture



def normalize_pitch(pitch):
    """
    Normalize the pitch angle to be within the range of [-90, 90].

    Args:
        pitch (float): The raw pitch angle in degrees.

    Returns:
        float: The normalized pitch angle.
    """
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


def compute_head_pose(facemesh, shape):
    """Estimates the head pose based on the detected landmarks."""
    """right_eye, left_eye, nose_tip, chin = landmarks_to_list(landmarks, landmark_nums=[33, 263, 1, 152]) if landmarks else (None, None, None, None)
    if any(l is None for l in [right_eye, left_eye, nose_tip, chin]):
        print("Insufficient landmarks for head pose estimation.")
        return None, None, None
    roll = np.arctan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0])
    pitch = np.arctan2(nose_tip[1] - chin[1], nose_tip[2] - chin[2])
    yaw = np.arctan2(left_eye[0] - right_eye[0], left_eye[2] - right_eye[2])
    return roll, pitch, yaw"""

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
    image_points = None

    if facemesh:
        image_points = mp_utils.facemesh_to_pixel_coordinates(facemesh, landmark_nums=landmark_nums, shape=shape)

    if image_points is None or len(image_points) != 6:
        print("Insufficient landmarks for head pose estimation.")
        return None, None, None

    image_points = np.asarray(image_points, dtype=np.float64)
    
    success, rotation_vector, translation_vector = cv2.solvePnP(face3Dmodel, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    
    if success is False:
        print("Head pose estimation failed.")
        return None, None, None
    
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    projection_matrix = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)
    pitch, yaw, roll = euler_angles.flatten()[:3]
    pitch = normalize_pitch(pitch)

    return pitch, yaw, roll


def compute_eye_angle(facemesh, shape, left: bool = True):
    if left:
        iris_indices = mp_utils.get_landmark_index("left_iris")
        eye_corners_indices = [362, 263]
        eye_lids_indices = [386, 374]
    else:
        iris_indices = mp_utils.get_landmark_index("right_iris")
        eye_corners_indices = [33, 133]
        eye_lids_indices = [159, 145]

    direction, angle = None, None
    if facemesh:
        iris = mp_utils.facemesh_to_pixel_coordinates(facemesh, landmark_nums=iris_indices, shape=shape)
        left_eye_corner, right_eye_corner = mp_utils.facemesh_to_pixel_coordinates(facemesh, landmark_nums=eye_corners_indices, shape=shape)
        upper_eye_lid, lower_eye_lid = mp_utils.facemesh_to_pixel_coordinates(facemesh, landmark_nums=eye_lids_indices, shape=shape)

        iris_center, _ = cv2.minEnclosingCircle(iris) if iris is not None else (None, None)
        iris_center = np.array(iris_center) if iris_center is not None else None

        eye_center = np.array([(left_eye_corner[0] + right_eye_corner[0]) / 2, (upper_eye_lid[1] + lower_eye_lid[1]) / 2]) if left_eye_corner is not None and right_eye_corner is not None and upper_eye_lid is not None and lower_eye_lid is not None else None
        direction_vect = (iris_center - eye_center) if iris_center is not None and eye_center is not None else None
        dist_to_eye_center = np.linalg.norm(direction_vect) if direction_vect is not None else None
        normalized_dist_to_eye_center = dist_to_eye_center / np.linalg.norm(right_eye_corner - left_eye_corner) if dist_to_eye_center is not None and left_eye_corner is not None and right_eye_corner is not None else None

        angle = np.arctan2(direction_vect[1], direction_vect[0]) * 180 / np.pi if direction_vect is not None else None
        direction = None
        if angle is not None and normalized_dist_to_eye_center is not None:
            if normalized_dist_to_eye_center < 0.1:
                direction = "center"
            elif angle < 45 or angle > -45:
                direction = "right"
            elif angle > 45 and angle < 135:
                direction = "up"
            elif angle > 135 or angle < -135:
                direction = "left"
            elif angle < -45 and angle > -135:
                direction = "down"
    return angle, direction, normalized_dist_to_eye_center

def main():
    args = build_parser()
    data_dir = args.data_dir
    image_name = args.image_name

    if not os.path.isabs(data_dir):
        data_dir = os.path.abspath(data_dir)
    image_path = os.path.join(data_dir, f"{image_name}.jpg")
    print(f"Processing image: {image_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = mp_utils.read_image(image_path)
    facemesh = mp_utils.build_facemesh(image)
    blendshapes = mp_utils.build_blendshapes_dict(image)

    nose_length = compute_nose_length(facemesh)
    horizontal_lip_aperture, vertical_lip_aperture = compute_lip_aperture(facemesh, nose_length)
    pitch, yaw, roll = compute_head_pose(facemesh, image.shape)
    blendshapes = blendshapes or {}
    angle_left_eye, direction_left_eye, dist_to_eye_center_left = compute_eye_angle(facemesh, image.shape, left=True)
    angle_right_eye, direction_right_eye, dist_to_eye_center_right = compute_eye_angle(facemesh, image.shape, left=False)

    print(f"Horizontal Lip Aperture: {horizontal_lip_aperture}")
    print(f"Vertical Lip Aperture: {vertical_lip_aperture}")
    print(f"Mouth Press Left / Right: {blendshapes.get('mouthPressLeft', 0)*100:.2f}% / {blendshapes.get('mouthPressRight', 0)*100:.2f}%")
    print(f"Head Pose - Pitch: {pitch:.2f}°, Yaw: {yaw:.2f}°, Roll: {roll:.2f}°")
    print(f"Left Eye Angle: {angle_left_eye:5.2f}°, Direction: {direction_left_eye}, Distance: {dist_to_eye_center_left*100:.2f}%")
    print(f"Right Eye Angle: {angle_right_eye:5.2f}°, Direction: {direction_right_eye}, Distance: {dist_to_eye_center_right*100:.2f}%")

def build_parser():
    parser = argparse.ArgumentParser(description="Compute metrics for feature analysis.")
    parser.add_argument("--data_dir", type=str, default="./Data/Children", help="Path to the directory containing the images.")
    parser.add_argument("--image_name", type=str, required=True, help="Name of the image file (without extension) to process.")
    return parser.parse_args()

if __name__ == "__main__":
    main()