import os
import sys
import contextlib
from typing import Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

import mediapipe as mp
from absl import logging as absl_logging
import cv2
import itertools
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


model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
mp_facemesh = mp.solutions.face_mesh #type: ignore

def root_path() -> str:
    """Returns the root path of the project."""
    import os
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_image(image_path: str) -> np.ndarray:
    """Reads an image from the given path and converts it to RGB format."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def build_facemesh(image: np.ndarray, static_image_mode: bool = True):
    """Builds the face mesh from the given image."""
    with suppress_stderr():
        facemesh = mp_facemesh.FaceMesh(static_image_mode=static_image_mode, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
        results = facemesh.process(image)
    if not results.multi_face_landmarks:
        print(f"No face detected .")
        return None
    return results.multi_face_landmarks[0] if results.multi_face_landmarks else None


def build_blendshapes(image: np.ndarray):
    """Extracts the blendshapes from the results of the face mesh detection."""
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True
    )

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    with suppress_stderr():
        landmarker = FaceLandmarker.create_from_options(options)
        results = landmarker.detect(mp_image)
    return results.face_blendshapes[0] if results.face_blendshapes else None


def facemesh_to_array(facemesh, landmark_nums: Optional[list[int]] = None, connections: Optional[list[tuple[int, int]]] = None):
    """Extracts the landmarks from the results of the face mesh detection."""
    extracted_landmarks = []
    if connections:
        start_nums = [connection[0] for connection in connections]
        end_nums = [connection[1] for connection in connections]
        return facemesh_to_array(facemesh, landmark_nums=start_nums), facemesh_to_array(facemesh, landmark_nums=end_nums)
    landmarks_list = [facemesh.landmark[num] for num in landmark_nums] if landmark_nums else facemesh.landmark
    for landmark in landmarks_list:
        x = landmark.x
        y = landmark.y
        z = landmark.z
        extracted_landmarks.append(np.array([x, y, z]))
    return np.array(extracted_landmarks)


def array_to_pixel_coordinates(landmarks: np.ndarray, shape: tuple[int, int, int], three_dimensional: bool = False):
    """Converts the landmarks to pixel coordinates."""
    pixel_coordinates = []
    for landmark in landmarks:
        h, w, _ = shape
        x, y, z = landmark
        pixel_coordinates.append(np.array([int(x * w), int(y * h)]) if not three_dimensional else np.array([int(x * w), int(y * h), int(z * h)]))
    return np.array(pixel_coordinates) 


def facemesh_to_pixel_coordinates(facemesh, landmark_nums: Optional[list[int]] = None, connections: Optional[list[tuple[int, int]]] = None, shape: Optional[tuple[int, int, int]] = None):
    """Extracts the landmarks from the results of the face mesh detection and converts them to pixel coordinates."""
    if shape is None:
        raise ValueError("shape is required to convert landmarks to pixel coordinates")
    if connections:
        start_nums = [connection[0] for connection in connections]
        end_nums = [connection[1] for connection in connections]
        start_landmarks, end_landmarks = facemesh_to_array(facemesh, landmark_nums=start_nums), facemesh_to_array(facemesh, landmark_nums=end_nums)
        if isinstance(start_landmarks, tuple) or isinstance(end_landmarks, tuple):
            raise ValueError("Unexpected connection landmark structure")
        start_pixels, end_pixels = array_to_pixel_coordinates(start_landmarks, shape), array_to_pixel_coordinates(end_landmarks, shape)
        return start_pixels, end_pixels
    landmarks_array = facemesh_to_array(facemesh, landmark_nums=landmark_nums)
    if isinstance(landmarks_array, tuple):
        raise ValueError("Unexpected landmark structure")
    return array_to_pixel_coordinates(landmarks_array, shape)


def blendshapes_to_dict(blendshapes):
    """Converts the blendshapes to a dictionary."""
    blendshape_dict = {}
    for blendshape in blendshapes:
        blendshape_dict[blendshape.category_name] = blendshape.score
    return blendshape_dict


def build_blendshapes_dict(image: np.ndarray):
    """Builds a dictionary of blendshapes from the given image."""
    results = build_facemesh(image)
    if results:
        blendshapes = build_blendshapes(image)
        blendshape_dict = blendshapes_to_dict(blendshapes)
        return blendshape_dict
    else:
        print("No face detected.")
        return None


def draw_landmarks(image: np.ndarray, image_name: str, facemesh, landmark_nums: Optional[list[int]] = None, thickness = 1, radius=1, line_color=(0, 255, 0), circle_color=(0, 0, 255)) -> np.ndarray:
    """Draws the landmarks on the image.
    If landmark_nums is provided, draws ONLY those points using OpenCV.
    Otherwise, draws the full face mesh using MediaPipe."""
    image = image.copy()  # Create a copy to avoid modifying the original image

    mp_drawing = mp.solutions.drawing_utils #type: ignore
    circle_spec = mp_drawing.DrawingSpec(thickness=thickness, circle_radius=radius, color=circle_color)
    line_spec = mp_drawing.DrawingSpec(thickness=thickness, color=line_color)

    if not facemesh:
        print("No face detected.")
        return image
    if landmark_nums:
        # Extract only the specified landmarks
        points = facemesh_to_pixel_coordinates(facemesh, landmark_nums=landmark_nums, image=image)
        connections = get_connections_from_indices(landmark_nums)
        start_points, end_points = facemesh_to_pixel_coordinates(facemesh, connections=connections, image=image)
        for point in points:
            cv2.circle(image, tuple(int(v) for v in point), radius, circle_color, thickness)
        for start, end in zip(start_points, end_points):
            cv2.line(image, tuple(int(v) for v in start), tuple(int(v) for v in end), line_color, thickness)

    else:
        # Draw the full face mesh using MediaPipe
        mp_drawing.draw_landmarks(
            image=image, 
            landmark_list=facemesh, 
            connections=mp_facemesh.FACEMESH_TESSELATION, 
            landmark_drawing_spec=circle_spec, 
            connection_drawing_spec=line_spec
        )

    output_path = f"{root_path()}/output"
    try:
        os.makedirs(output_path, exist_ok=True)
        save_path = f"{output_path}/{image_name}.jpg"
        # Convert RGB to BGR for saving
        cv2.imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"Image saved successfully to: {save_path}")
        return image
    except Exception as e:
        print(f"Error saving image: {e}")
        return image


def get_landmark_index(landmark_name: str) -> list[int]:
    """Returns the index of the given landmark name."""
    landmark_name = landmark_name.upper()
    LANDMARKS = {
        "LIPS": mp_facemesh.FACEMESH_LIPS,
        "LEFT_EYE": mp_facemesh.FACEMESH_LEFT_EYE,
        "LEFT_IRIS": mp_facemesh.FACEMESH_LEFT_IRIS,
        "LEFT_EYEBROW": mp_facemesh.FACEMESH_LEFT_EYEBROW,
        "RIGHT_EYE": mp_facemesh.FACEMESH_RIGHT_EYE,
        "RIGHT_IRIS": mp_facemesh.FACEMESH_RIGHT_IRIS,
        "RIGHT_EYEBROW": mp_facemesh.FACEMESH_RIGHT_EYEBROW,
        "FACE_OVAL": mp_facemesh.FACEMESH_FACE_OVAL,
        "NOSE": mp_facemesh.FACEMESH_NOSE,
        "CONTOURS": mp_facemesh.FACEMESH_CONTOURS,
    }
    if landmark_name not in LANDMARKS:
        raise ValueError(f"Invalid landmark name: {landmark_name}. Valid names are: {list(LANDMARKS.keys())}")
    return list(set(itertools.chain(*LANDMARKS[landmark_name])))


def get_connections_from_name(landmark_name: str) -> list[tuple[int, int]]:
    """Returns the connections of the given landmark name."""
    CONNECTIONS = {
        "LIPS": mp_facemesh.FACEMESH_LIPS,
        "LEFT_EYE": mp_facemesh.FACEMESH_LEFT_EYE,
        "LEFT_IRIS": mp_facemesh.FACEMESH_LEFT_IRIS,
        "LEFT_EYEBROW": mp_facemesh.FACEMESH_LEFT_EYEBROW,
        "RIGHT_EYE": mp_facemesh.FACEMESH_RIGHT_EYE,
        "RIGHT_IRIS": mp_facemesh.FACEMESH_RIGHT_IRIS,
        "RIGHT_EYEBROW": mp_facemesh.FACEMESH_RIGHT_EYEBROW,
        "FACE_OVAL": mp_facemesh.FACEMESH_FACE_OVAL,
        "NOSE": mp_facemesh.FACEMESH_NOSE,
        "CONTOURS": mp_facemesh.FACEMESH_CONTOURS,
    }
    if landmark_name not in CONNECTIONS:
        raise ValueError(f"Invalid landmark name: {landmark_name}. Valid names are: {list(CONNECTIONS.keys())}")
    return CONNECTIONS[landmark_name]


def get_connections_from_indices(landmark_indices: list[int]) -> list[tuple[int, int]]:
    """Returns the connections of the given landmark indices."""
    all_connections = list(mp_facemesh.FACEMESH_TESSELATION)
    connections = [conn for conn in all_connections if conn[0] in landmark_indices and conn[1] in landmark_indices]
    return connections


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.dirname(root_path())), "Data")
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found at {data_dir}.")
    
    image_name = "1_F8_Angry"
    image_path = f"{data_dir}/Children/DEFSS/{image_name}.jpg"
    image = read_image(image_path)
    facemesh = build_facemesh(image)
    
    if facemesh:
        blendshapes = build_blendshapes_dict(image)
        if blendshapes:
            print("Blendshapes detected:")
            for name, score in blendshapes.items():
                print(f"    {name}: {score * 100:.2f}%")
        else:
            print("No blendshapes detected.")

        landmarks = facemesh_to_array(facemesh)
        left_eye_indices = get_landmark_index("LEFT_EYE")
        right_eye_indices = get_landmark_index("RIGHT_EYE")
        print(f"Left eye indices: {left_eye_indices}")
        print(f"Right eye indices: {right_eye_indices}")
        
        # Draw full face
        draw_landmarks(image, image_name, facemesh, line_color=(255,255,255), circle_color=(0,0,0))
        
        # Draw only eyes
        draw_landmarks(image, image_name + "_eyes", facemesh, landmark_nums=left_eye_indices + right_eye_indices, line_color=(255,0,0), circle_color=(0,255,0))
        
        print("Done!")
    else:
        print("No face detected.")
