import os
import sys
import csv
import numpy as np
from enum import IntEnum
from abc import ABC, abstractmethod
import cv2

# Navigate Up 3 levels : data_study -> src -> Feature Analysis
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import src.utils.mediapipe_utils as mp_utils
import src.data_study.compute_metrics as metrics
import src.utils.stats_utils as stats_utils


class FeatureIndex(IntEnum):
    """Enum for feature indices in the analysis results."""
    IMAGE = 0
    HORIZONTAL_LIP_APERTURE = 1
    VERTICAL_LIP_APERTURE = 2
    PITCH = 3
    YAW = 4
    ROLL = 5
    LEFT_EYE_ANGLE = 6
    LEFT_EYE_DIRECTION = 7
    LEFT_EYE_DISTANCE = 8
    RIGHT_EYE_ANGLE = 9
    RIGHT_EYE_DIRECTION = 10
    RIGHT_EYE_DISTANCE = 11
    MOUTH_PRESS_LEFT = 12
    MOUTH_PRESS_RIGHT = 13


FEATURE_NAMES = [e.name.lower() for e in FeatureIndex]


class BaseDatasetAnalyzer(ABC):
    """
    Abstract base class for extracting and analyzing facial metrics using Mediapipe.
    Handles single-frame landmark analysis, logging and summary reporting.
    """
    def __init__(self, data_dir: str, output_dir: str, log: bool = False,
                 summary: bool = False, plot: bool = False):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.log = log
        self.summary = summary
        self.plot = plot
        self.dataset_name = os.path.basename(os.path.normpath(data_dir))

        if (self.log or self.summary or self.plot) and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        self.categorical_indices = [FeatureIndex.IMAGE, FeatureIndex.LEFT_EYE_DIRECTION, FeatureIndex.RIGHT_EYE_DIRECTION]
        self.numeric_indices = [i for i in range(len(FEATURE_NAMES)) if i not in self.categorical_indices]
        self.numeric_names = [FEATURE_NAMES[i] for i in self.numeric_indices]

        self.detector = mp_utils.FaceLandmarkerDetector()


    def extract_frame_features(self, image_name: str, image: np.ndarray, output_array: np.ndarray) -> bool:
        """Extracts facial metrics from a single frame and populates the output array."""
        result = self.detector.process(image)

        if result.landmarks_np is None:
            output_array.fill(np.nan)
            return False


        nose_length = metrics.compute_nose_length(result.landmarks_np, shape=image.shape)
        h_lip, v_lip = metrics.compute_lip_aperture(result.landmarks_np, nose_length)
        pitch, yaw, roll = metrics.compute_head_pose(result.landmarks_np, image.shape)

        angle_l, dir_l, dist_l = metrics.compute_eye_angle(result.landmarks_np, image.shape, left=True)
        angle_r, dir_r, dist_r = metrics.compute_eye_angle(result.landmarks_np, image.shape, left=False)

        output_array[FeatureIndex.IMAGE] = os.path.basename(image_name)
        output_array[FeatureIndex.HORIZONTAL_LIP_APERTURE] = h_lip
        output_array[FeatureIndex.VERTICAL_LIP_APERTURE] = v_lip
        output_array[FeatureIndex.PITCH] = pitch
        output_array[FeatureIndex.YAW] = yaw
        output_array[FeatureIndex.ROLL] = roll
        output_array[FeatureIndex.LEFT_EYE_ANGLE] = angle_l
        output_array[FeatureIndex.LEFT_EYE_DIRECTION] = dir_l
        output_array[FeatureIndex.LEFT_EYE_DISTANCE] = dist_l
        output_array[FeatureIndex.RIGHT_EYE_ANGLE] = angle_r
        output_array[FeatureIndex.RIGHT_EYE_DIRECTION] = dir_r
        output_array[FeatureIndex.RIGHT_EYE_DISTANCE] = dist_r
        output_array[FeatureIndex.MOUTH_PRESS_LEFT] = result.blendshapes.get("mouthPressLeft", 0)
        output_array[FeatureIndex.MOUTH_PRESS_RIGHT] = result.blendshapes.get("mouthPressRight", 0)
        return True


    def save_summary_stats(self, output_array: np.ndarray, prefix: str) -> dict:
        """Computes and saves summary statistics for the analyzed dataset."""

        numeric_data = output_array[:, self.numeric_indices].astype(float)

        summary_stats = stats_utils.compute_matrix_stats(numeric_data, self.numeric_names)
        if self.summary and summary_stats:
            summary_path = os.path.join(self.output_dir, f"summary_{prefix}_{self.dataset_name}.csv")
            with open(summary_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Feature", "Min", "Max", "Mean", "Median", "Std_Dev"])
                for feature, stats in summary_stats.items():
                    writer.writerow([feature, stats["min"], stats["max"], stats["mean"], stats["median"], stats["std_dev"]])
        return summary_stats


    @abstractmethod
    def parse_dataset(self):
        """Extract data and return parsed structures and matrices."""
        pass


    @abstractmethod
    def save_log(self, parsed_data):
        """Write raw frame-level or image-level records to CSV."""
        pass


    @abstractmethod
    def save_plots(self, parsed_data):
        """Generate and save mode-specific plots (Histograms vs. Temporal Curves)."""
        pass


    def run(self):
        """Template Method: Orchestrates the execution pipeline cleanly in 4 steps."""
        parsed_data = self.parse_dataset()
        
        if self.log:
            self.save_log(parsed_data)

        if self.plot:
            self.save_plots(parsed_data)
        return parsed_data


class ImageDatasetAnalyzer(BaseDatasetAnalyzer):
    """Process static image datasets, extracting facial metrics from each image and saving results."""
    def __init__(self, data_dir: str, output_dir: str, log: bool = False,
                 summary: bool = False, plot: bool = False, histogram_bins: int = 10):
        super().__init__(data_dir, output_dir, log, summary, plot)
        self.histogram_bins = histogram_bins


    def parse_dataset(self) -> tuple[np.ndarray, list[str]]:
        """Extracts facial metrics from each image in the dataset and returns a structured array."""
        image_files = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_files.append(os.path.join(root, file))

        total_images = len(image_files)
        matrix_buffer = np.empty((total_images, len(FEATURE_NAMES)), dtype=object)
        valid_identifiers = []
        row_idx = 0

        for i, image_path in enumerate(image_files):
            progress_bar = f"|{'█' * int(20 * (i + 1) / total_images):<20}| {(i + 1) / total_images * 100:.1f}% [{i + 1}/{total_images}]"
            print(f"Processing {self.dataset_name.upper()} {progress_bar}", end='\r')
            image = mp_utils.read_image(image_path)
            if image is not None:
                success = self.extract_frame_features(os.path.basename(image_path), image, matrix_buffer[row_idx])
                if success:
                    valid_identifiers.append(os.path.basename(image_path))
                    row_idx += 1
        print()

        dataset_matrix = matrix_buffer[:row_idx]
        self.save_summary_stats(dataset_matrix, prefix="image")
        return dataset_matrix, valid_identifiers


    def save_log(self, parsed_data: tuple[np.ndarray, list[str]]):
        """Saves the extracted facial metrics to a CSV log file."""
        dataset_matrix, _ = parsed_data
        if dataset_matrix.size == 0:
            print(f"No valid images found in {self.dataset_name}. Log file will not be created.")
            return
        
        log_path = os.path.join(self.output_dir, f"log_images_{self.dataset_name}.csv")
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(FEATURE_NAMES)
            writer.writerows(dataset_matrix)
        print(f"Log file saved to: {log_path}")


    def save_plots(self, parsed_data: tuple[np.ndarray, list[str]]):
        """Generates and saves histograms for each facial metric."""
        dataset_matrix, _ = parsed_data
        if dataset_matrix.size == 0:
            print(f"No valid images found in {self.dataset_name}. Plots will not be created.")
            return

        plot_dir = os.path.join(self.output_dir, f"plots_images_{self.dataset_name}")
        os.makedirs(plot_dir, exist_ok=True)

        for i, feature in zip(self.numeric_indices, self.numeric_names):
            values = dataset_matrix[:, i].astype(float)
            values = values[~np.isnan(values)]  # Filter out NaN values
            if values.size == 0: continue  # Skip plotting if no valid values
            plot_path = os.path.join(plot_dir, f"histogram_{feature}_{self.dataset_name}.png")
            stats_utils.plot(values, plot_type="histogram", title=f"{feature.replace('_', ' ').title()} Histogram",
                             xlabel=feature.replace('_', ' ').title(), ylabel="Frequency", bins=self.histogram_bins,
                             save_path=plot_path)
            print(f"Histogram for {feature} saved to: {plot_path}")