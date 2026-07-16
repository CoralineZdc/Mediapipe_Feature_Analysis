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
import Feature_Analysis.src.data_study.compute_metrics as metrics


def analyze_image(image_path,log_file=None):
    image = mp_utils.read_image(image_path)
    facemesh = mp_utils.build_facemesh(image)
    blendshapes = mp_utils.build_blendshapes_dict(image)

    nose_length = metrics.compute_nose_length(facemesh, shape=image.shape)
    horizontal_lip_aperture, vertical_lip_aperture = metrics.compute_lip_aperture(facemesh, nose_length)
    pitch, yaw, roll = metrics.compute_head_pose(facemesh, image.shape)
    angle_left_eye, direction_left_eye, dist_to_eye_center_left = metrics.compute_eye_angle(facemesh, image.shape, left=True)
    angle_right_eye, direction_right_eye, dist_to_eye_center_right = metrics.compute_eye_angle(facemesh, image.shape, left=False)



def analyze_dataset(data_dir, log_file=None):
    """
    Analyze all images in the specified directory and compute metrics for each image.

    Args:
        data_dir (str): Path to the directory containing the images.
        output_dir (str): Path to the directory where the results will be saved.
    """
    if not os.path.exists(data_dir):
        print(f"Error: The specified data directory '{data_dir}' does not exist.")
        print("Your current working directory is: ", os.getcwd(), " ensure that the data_dir is in the correct location relative to your current working directory.")
        sys.exit(1)



    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(root, file)
                analyze_image(image_path, log_file=log_file)
        for dir in dirs:
            analyze_dataset(os.path.join(root, dir), log_file=log_file)



def build_parser():
    parser = argparse.ArgumentParser(description="Analyze a dataset of images and compute metrics.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the directory containing the images.")
    parser.add_argument("--output_dir", type=str, default="output", help="Path to the directory where the results will be saved.")
    return parser.parse_args()


def main():
    args = build_parser()
    data_dir = args.data_dir
    output_dir = args.output_dir
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(os.getcwd(), data_dir) # Assuming the current working directory is the project root
        print(f"Converted data_dir to absolute path: {data_dir}")

    if not os.path.isabs(output_dir):
        feature_analysis_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        output_dir = os.path.join(feature_analysis_dir, output_dir)
        print(f"Converted output_dir to absolute path: {output_dir}")

    dataset = args.data_dir.split(os.sep)[-1]  # Get the last part of the path as dataset name
    log_file = os.path.join(output_dir, f"log_{dataset}.csv")

    with open(log_file, 'w') as f:
        f.write("Image,Horizontal_Lip_Aperture,Vertical_Lip_Aperture,Mouth_Press_Left,Mouth_Press_Right,Pitch,Yaw,Roll,Left_Eye_Angle,Left_Eye_Direction,Left_Eye_Distance,Right_Eye_Angle,Right_Eye_Direction,Right_Eye_Distance\n")
    analyze_dataset(data_dir, log_file=log_file)


if __name__ == "__main__":
    main()