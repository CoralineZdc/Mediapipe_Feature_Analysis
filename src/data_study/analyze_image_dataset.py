import os
import sys
import argparse
import numpy as np
import cv2

# Navigate Up 3 levels : data_study -> src -> Feature Analysis
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import src.utils.mediapipe_utils as mp_utils
import src.data_study.compute_metrics as metrics
import src.utils.stats_utils as stats_utils


def analyze_image(image_path,log_file=None) -> dict:
    image = mp_utils.read_image(image_path)
    facemesh = mp_utils.build_facemesh(image)
    blendshapes = mp_utils.build_blendshapes_dict(image)

    nose_length = metrics.compute_nose_length(facemesh, shape=image.shape)
    horizontal_lip_aperture, vertical_lip_aperture = metrics.compute_lip_aperture(facemesh, nose_length)
    pitch, yaw, roll = metrics.compute_head_pose(facemesh, image.shape)
    angle_left_eye, direction_left_eye, dist_to_eye_center_left = metrics.compute_eye_angle(facemesh, image.shape, left=True)
    angle_right_eye, direction_right_eye, dist_to_eye_center_right = metrics.compute_eye_angle(facemesh, image.shape, left=False)

    image_analysis_results = {
        "Image": os.path.basename(image_path),
        "Horizontal_Lip_Aperture": horizontal_lip_aperture,
        "Vertical_Lip_Aperture": vertical_lip_aperture,
        "Pitch": pitch,
        "Yaw": yaw,
        "Roll": roll,
        "Left_Eye_Angle": angle_left_eye,
        "Left_Eye_Direction": direction_left_eye,
        "Left_Eye_Distance": dist_to_eye_center_left,
        "Right_Eye_Angle": angle_right_eye,
        "Right_Eye_Direction": direction_right_eye,
        "Right_Eye_Distance": dist_to_eye_center_right,
        "Mouth_Press_Left": blendshapes.get("mouthPressLeft", 0) if blendshapes else 0,
        "Mouth_Press_Right": blendshapes.get("mouthPressRight", 0) if blendshapes else 0
    }

    if log_file:
        with open(log_file, 'a') as f:
            f.write(f"{image_analysis_results['Image']},{image_analysis_results['Horizontal_Lip_Aperture']},{image_analysis_results['Vertical_Lip_Aperture']},{image_analysis_results['Mouth_Press_Left']},{image_analysis_results['Mouth_Press_Right']},{image_analysis_results['Pitch']},{image_analysis_results['Yaw']},{image_analysis_results['Roll']},{image_analysis_results['Left_Eye_Angle']},{image_analysis_results['Left_Eye_Direction']},{image_analysis_results['Left_Eye_Distance']},{image_analysis_results['Right_Eye_Angle']},{image_analysis_results['Right_Eye_Direction']},{image_analysis_results['Right_Eye_Distance']}\n")

    return image_analysis_results



def analyze_dataset(data_dir, log_file=None) -> list[dict]:
    """
    Analyze all images in the specified directory and compute metrics for each image.

    Args:
        data_dir (str): Path to the directory containing the images.
        log_file (str): Path to the log file where results will be saved.
    """
    if not os.path.exists(data_dir):
        print(f"Error: The specified data directory '{data_dir}' does not exist.")
        print("Your current working directory is: ", os.getcwd(), " ensure that the data_dir is in the correct location relative to your current working directory.")
        sys.exit(1)

    results = []
    for root, dirs, files in os.walk(data_dir):
        for i, file in enumerate(files):
            print(f"Processing directory {root} |{'█' * int(20 * (i+1) / len(files)):<20}| {(i+1)/len(files)*100:.1f}% [{i+1}/{len(files)}]", end='\r')
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(root, file)
                image_analysis_results = analyze_image(image_path, log_file=log_file)
                results.append(image_analysis_results)
        for dir in dirs:
            subdir_results = analyze_dataset(os.path.join(root, dir), log_file=log_file)
            results.extend(subdir_results)

    return results



def build_parser():
    parser = argparse.ArgumentParser(description="Analyze a dataset of images and compute metrics.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the directory containing the images.")
    parser.add_argument("--output_dir", type=str, default="output", help="Path to the directory where the results will be saved.")
    parser.add_argument("--save_log", action="store_true", help="Flag to save the results to a log file.")
    parser.add_argument("--save_histograms", action="store_true", help="Flag to save histograms of the computed metrics.")
    parser.add_argument("--show_histograms", action="store_true", help="Flag to display histograms of the computed metrics.")
    parser.add_argument("--save_summary", action="store_true", help="Flag to save summary statistics of the computed metrics.")
    parser.add_argument("--histogram_bins", type=int, default=10, help="Number of bins for the histograms.")
    return parser.parse_args()


def main():
    args = build_parser()
    data_dir = args.data_dir
    output_dir = args.output_dir
    """if not os.path.isabs(data_dir):
        data_dir = os.path.join(os.getcwd(), data_dir) # Assuming the current working directory is the project root
        print(f"Converted data_dir to absolute path: {data_dir}")"""

    if not os.path.isabs(output_dir):
        feature_analysis_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        output_dir = os.path.join(feature_analysis_dir, output_dir)

    dataset = args.data_dir.split(os.sep)[-1]  # Get the last part of the path as dataset name
            
    if args.save_log : 
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
        
        log_file = os.path.join(output_dir, f"log_{dataset}.csv")

        with open(log_file, 'w') as f:
            f.write("Image,Horizontal_Lip_Aperture,Vertical_Lip_Aperture,Mouth_Press_Left,Mouth_Press_Right,Pitch,Yaw,Roll,Left_Eye_Angle,Left_Eye_Direction,Left_Eye_Distance,Right_Eye_Angle,Right_Eye_Direction,Right_Eye_Distance\n")
    else:
        log_file = None

    results = analyze_dataset(data_dir, log_file=log_file if args.save_log else None)

    print(f"\nAnalysis complete. Results saved to: {log_file}" if args.save_log else "\nAnalysis complete. No log file was saved.")

    summary_stats = stats_utils.summarize_list(results)

    print("Summary Statistics:")
    for column, stats in summary_stats.items():
        print(f"  {column}: Min={stats['min']}, Max={stats['max']}, Mean={stats['mean']}, Median={stats['median']}, Std_Dev={stats['std_dev']}")

    if args.save_summary:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")

        summary_file = os.path.join(output_dir, f"summary_stats_{dataset}.csv")

        with open(summary_file, 'w') as f:
            f.write("Column,Min,Max,Mean,Median,Std_Dev\n")
            for column, stats in summary_stats.items():
                f.write(f"{column},{stats['min']},{stats['max']},{stats['mean']},{stats['median']},{stats['std_dev']}\n")

        print(f"Summary statistics saved to: {summary_file}")

    if args.save_histograms:
        if not os.path.exists(os.path.join(output_dir, f"plots_{dataset}")):
            os.makedirs(os.path.join(output_dir, f"plots_{dataset}"))
    for column in results[0].keys():
        values = [item[column] for item in results if item[column] is not None]
        if type(values[0]) == str:  # Skip string columns
            continue
        save_path = os.path.join(output_dir, f"plots_{dataset}/{column}_histogram.png") if args.save_histograms else None
        stats_utils.plot_histogram(values, title=f"Histogram of {column}", xlabel=column, ylabel="Frequency", bins=args.histogram_bins, save_path=save_path, show_histogram=args.show_histograms)


if __name__ == "__main__":
    main()