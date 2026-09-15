import os
import sys
import csv
import json
from typing import Any, List, Optional, Tuple, Union
import numpy as np
import polars as pl
import pyarrow.parquet as pq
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
    """Enum for numeric feature indices in the analysis matrices."""
    HORIZONTAL_LIP_APERTURE = 0
    VERTICAL_LIP_APERTURE = 1
    PITCH = 2
    YAW = 3
    ROLL = 4
    LEFT_EYE_ANGLE = 5
    LEFT_EYE_DIRECTION = 6
    LEFT_EYE_DISTANCE = 7
    RIGHT_EYE_ANGLE = 8
    RIGHT_EYE_DIRECTION = 9
    RIGHT_EYE_DISTANCE = 10
    MOUTH_PRESS_LEFT = 11
    MOUTH_PRESS_RIGHT = 12


FEATURE_NAMES = [e.name.lower() for e in FeatureIndex]


class BaseDatasetAnalyzer(ABC):
    """
    Abstract base class for extracting and analyzing facial metrics using Mediapipe.
    Handles single-frame landmark analysis, logging, and summary reporting.
    """
    def __init__(self, data_dir: str, output_dir: str, log: bool = False,
                 summary: bool = False, plot: bool = False, individual_plots: bool = False):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.log = log
        self.summary = summary
        self.plot = plot
        self.individual_plots = individual_plots
        self.dataset_name = os.path.basename(os.path.normpath(data_dir))

        if (self.log or self.summary or self.plot) and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir, exist_ok=True)

        self.categorical_indices = [FeatureIndex.LEFT_EYE_DIRECTION, FeatureIndex.RIGHT_EYE_DIRECTION]
        self.numeric_indices = [i for i in range(len(FEATURE_NAMES)) if i not in self.categorical_indices]
        self.numeric_names = [FEATURE_NAMES[i] for i in self.numeric_indices]

        self.detector = mp_utils.FaceLandmarkerDetector()
        self.data = self._parse_dataset()

    def extract_frame_features(self, image: np.ndarray, output_array: np.ndarray) -> bool:
        """Extracts facial metrics from a single frame and populates a float array."""
        result = self.detector.process(image)

        if result.landmarks_np is None:
            output_array.fill(np.nan)
            return False

        nose_length = metrics.compute_nose_length(result.landmarks_np, shape=image.shape)
        h_lip, v_lip = metrics.compute_lip_aperture(result.landmarks_np, nose_length)
        pitch, yaw, roll = metrics.compute_head_pose(result.landmarks_np, image.shape)

        angle_l, dir_l, dist_l = metrics.compute_eye_angle(result.landmarks_np, image.shape, left=True)
        angle_r, dir_r, dist_r = metrics.compute_eye_angle(result.landmarks_np, image.shape, left=False)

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
        output_array[FeatureIndex.MOUTH_PRESS_LEFT] = result.blendshapes.get("mouthPressLeft", 0.0)
        output_array[FeatureIndex.MOUTH_PRESS_RIGHT] = result.blendshapes.get("mouthPressRight", 0.0)
        return True

    def _build_feature_groups(self, dataset_matrix: np.ndarray) -> dict:
        """Helper method to group dataset columns into homogeneous metric sets."""
        def get_clean(idx: int) -> np.ndarray:
            arr = dataset_matrix[:, idx].astype(float)
            return arr[~np.isnan(arr)]

        return {
            "lip_aperture": {
                "title": "Lip Aperture",
                "ylabel": "Normalized Ratio",
                "features": {
                    "Horizontal Lip": get_clean(FeatureIndex.HORIZONTAL_LIP_APERTURE),
                    "Vertical Lip": get_clean(FeatureIndex.VERTICAL_LIP_APERTURE)
                }
            },
            "mouth_press": {
                "title": "Mouth Press Intensity",
                "ylabel": "Blendshape [0.0 - 1.0]",
                "features": {
                    "Mouth Press Left": get_clean(FeatureIndex.MOUTH_PRESS_LEFT),
                    "Mouth Press Right": get_clean(FeatureIndex.MOUTH_PRESS_RIGHT)
                }
            },
            "head_pose": {
                "title": "Head Pose Angles",
                "ylabel": "Degrees (°)",
                "features": {
                    "Pitch": get_clean(FeatureIndex.PITCH),
                    "Yaw": get_clean(FeatureIndex.YAW),
                    "Roll": get_clean(FeatureIndex.ROLL)
                }
            },
            "eye_angle": {
                "title": "Eye Gaze Angle",
                "ylabel": "Degrees (°)",
                "features": {
                    "Left Eye Angle": get_clean(FeatureIndex.LEFT_EYE_ANGLE),
                    "Right Eye Angle": get_clean(FeatureIndex.RIGHT_EYE_ANGLE)
                }
            },
            "eye_distance": {
                "title": "Eye-to-Camera Distance",
                "ylabel": "Normalized Units",
                "features": {
                    "Left Eye Distance": get_clean(FeatureIndex.LEFT_EYE_DISTANCE),
                    "Right Eye Distance": get_clean(FeatureIndex.RIGHT_EYE_DISTANCE)
                }
            }
        }

    @abstractmethod
    def _parse_dataset(self) -> Any:
        """Internal parser method executed at instantiation."""
        pass

    @abstractmethod
    def enumerate_data(self) -> List[Tuple[int, Any]]:
        """Enumerate the parsed dataset, yielding tuples of (index, data)."""
        pass

    @abstractmethod
    def display_dataset_summary(self, save_csv: bool = False) -> dict:
        """Display and optionally save a summary of the dataset metrics."""
        pass

    @abstractmethod
    def display_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Display summary statistics for a specific item."""
        pass

    @abstractmethod
    def save_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Save summary statistics for a specific item to disk."""
        pass

    @abstractmethod
    def save_dataset_plots(self, output_folder: Optional[str] = None):
        """Generate and save dataset-wide distribution plots."""
        pass

    @abstractmethod
    def save_item_plots(self, item_id: int, frame_id: Optional[int] = None, output_folder: Optional[str] = None):
        """Generate and save plots for a specific item."""
        pass


class ImageDatasetAnalyzer(BaseDatasetAnalyzer):
    """Process static image datasets, extracting facial metrics from each image and saving results."""
    def __init__(self, data_dir: str, output_dir: str, log: bool = False,
                 summary: bool = False, plot: bool = False, histogram_bins: int = 10):
        super().__init__(data_dir, output_dir, log, summary, plot)
        self.histogram_bins = histogram_bins


    def _parse_dataset(self) -> tuple[list[str], np.ndarray]:
        """Extracts facial metrics from each image in the dataset and returns a structured array."""
        image_files = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_files.append(os.path.join(root, file))

        total_images = len(image_files)
        matrix_buffer = np.full((total_images, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
        valid_identifiers = []
        row_idx = 0

        for i, image_path in enumerate(image_files):
            progress_bar = f"|{'█' * int(20 * (i + 1) / total_images):<20}| {(i + 1) / total_images * 100:.1f}% [{i + 1}/{total_images}]"
            print(f"Processing {self.dataset_name.upper()} {progress_bar}", end='\r')
            image = mp_utils.read_image(image_path)
            if image is not None:
                success = self.extract_frame_features(image, matrix_buffer[row_idx])
                if success:
                    valid_identifiers.append(os.path.basename(image_path))
                    row_idx += 1
        print()
        return valid_identifiers, matrix_buffer[:row_idx]


    def enumerate_data(self) -> List[Tuple[int, str]]:
        """Enumerate the parsed dataset, yielding tuples of (index, image_name)."""
        identifiers, _ = self.data
        return [(index, image_name) for index, image_name in enumerate(identifiers)]


    def display_dataset_summary(self, save_csv: bool = False) -> dict:
        """Display and optionally save a summary of the dataset metrics."""
        _, dataset_matrix = self.data
        numeric_data = dataset_matrix[:, self.numeric_indices].astype(float)

        stats = {}
        print(f"\n================ DATASET SUMMARY: {self.dataset_name} ================")
        print(f"{'Feature':<25} | {'Min':<8} | {'Max':<8} | {'Mean':<8} | {'Median':<8} | {'Std':<8}")
        print("-" * 75)

        for idx, col_idx in enumerate(self.numeric_indices):
            name = self.numeric_names[idx]
            vals = numeric_data[:, idx]
            clean_vals = vals[~np.isnan(vals)]

            if len(clean_vals) > 0:
                s = {
                    "min": float(np.min(clean_vals)),
                    "max": float(np.max(clean_vals)),
                    "mean": float(np.mean(clean_vals)),
                    "median": float(np.median(clean_vals)),
                    "std": float(np.std(clean_vals))
                }
            else:
                s = {"min": np.nan, "max": np.nan, "mean": np.nan, "median": np.nan, "std": np.nan}

            stats[name] = s
            print(f"{name:<25} | {s['min']:<8.3f} | {s['max']:<8.3f} | {s['mean']:<8.3f} | {s['median']:<8.3f} | {s['std']:<8.3f}")

        if save_csv:
            csv_path = os.path.join(self.output_dir, f"summary_{self.dataset_name}.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Feature", "Min", "Max", "Mean", "Median", "Std"])
                for name, s in stats.items():
                    writer.writerow([name, s["min"], s["max"], s["mean"], s["median"], s["std"]])
            print(f"\nSummary statistics saved to {csv_path}")

        return stats


    def display_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Display summary statistics for a specific image."""
        identifiers, dataset_matrix = self.data
        if item_id < 0 or item_id >= len(identifiers):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(identifiers)} items.")

        image_name = identifiers[item_id]
        row = dataset_matrix[item_id]

        stats = {}
        print(f"\n================ IMAGE STATS [{item_id}]: {image_name} ================")
        print(f"{'Feature':<25} | {'Value':<15}")
        print("-" * 45)

        for idx, feature in enumerate(FEATURE_NAMES):
            value = row[idx]
            stats[feature] = value
            print(f"{feature:<25}: {value:<15}")

        return stats
    

    def save_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
            stats = self.display_item_stats(item_id, frame_id)
            identifiers, _ = self.data
            image_name = identifiers[item_id]
            
            csv_path = os.path.join(self.output_dir, f"stats_item_{item_id}_{image_name}.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Feature", "Value"])
                for feature, val in stats.items():
                    writer.writerow([feature, val])
            print(f"Item stats saved to {csv_path}")
            return stats


    def save_dataset_plots(self, output_folder: Optional[str] = None):
        """Generate and save dataset-wide distribution plots for the extracted metrics."""
        target_dir = output_folder or os.path.join(self.output_dir, f"plots_images_{self.dataset_name}")
        os.makedirs(target_dir, exist_ok=True)
        _, dataset_matrix = self.data

        groups = self._build_feature_groups(dataset_matrix)

        # 1. Mouth Press & Lip Aperture (Side-by-side)
        stats_utils.plot_grouped_violin_panels(
            grouped_data=[groups["mouth_press"], groups["lip_aperture"]],
            title=f"Mouth Press & Lip Aperture Metrics - {self.dataset_name}",
            save_path=os.path.join(target_dir, "violin_mouth_and_lips.png")
        )

        # 2. Eye Angle, Eye Distance, and Head Pose (Side-by-side triplet)
        stats_utils.plot_grouped_violin_panels(
            grouped_data=[groups["eye_angle"], groups["eye_distance"], groups["head_pose"]],
            title=f"Gaze & Head Pose Metrics - {self.dataset_name}",
            save_path=os.path.join(target_dir, "violin_eyes_and_pose.png")
        )

        # 3. Categorical Eye Directions
        eye_dirs = np.concatenate([
            dataset_matrix[:, FeatureIndex.LEFT_EYE_DIRECTION],
            dataset_matrix[:, FeatureIndex.RIGHT_EYE_DIRECTION]
        ])
        stats_utils.plot_categorical_histogram(
            eye_dirs,
            title=f"Eye Direction Distribution - {self.dataset_name}",
            save_path=os.path.join(target_dir, "eye_direction_histogram.png")
        )

        # 4. Global Correlation Matrix Heatmap
        numeric_matrix = dataset_matrix[:, self.numeric_indices].astype(float)
        stats_utils.plot_correlation_matrix(
            numeric_matrix,
            feature_names=self.numeric_names,
            title=f"Correlation Matrix - {self.dataset_name}",
            save_path=os.path.join(target_dir, "correlation_matrix.png")
        )
        print(f"Global dataset plots saved to: {target_dir}")


    def save_item_plots(self, item_id: int, frame_id: Optional[int] = None, output_folder: Optional[str] = None):
        """Generate and save plots for a specific image."""
        target_dir = output_folder or os.path.join(self.output_dir, f"plots_images_{self.dataset_name}")
        os.makedirs(target_dir, exist_ok=True)

        item_data = self.display_item_stats(item_id)
        identifiers, dataset_matrix = self.data
        numeric_dict = {name: dataset_matrix[:, self.numeric_indices[i]] for i, name in enumerate(self.numeric_names)}

        if item_id < 0 or item_id >= len(identifiers):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(identifiers)} items.")

        # Highlight item values on global distributions
        pins = {name: item_data[name] for name in self.numeric_names if item_data[name] is not None}
        stats_utils.plot_numeric_box_violin(
            numeric_dict,
            title=f"Item [{item_id}] Pinpointed on Global Distribution",
            highlight_points=pins,
            save_path=os.path.join(target_dir, f"pinpointed_item_{item_id}.png")
        )
        print(f"Item plots saved to: {target_dir}")



class VideoDatasetAnalyzer(BaseDatasetAnalyzer):
    """Process video datasets, extracting facial metrics from each frame and saving results."""
    def __init__(self, data_dir: str, output_dir: str, log: bool = False,
                 summary: bool = False, plot: bool = False, frame_stride: int = 1,
                 cache_dir: Optional[str] = None):
        super().__init__(data_dir, output_dir, log, summary, plot)
        self.frame_stride = frame_stride
        self.cache_dir = cache_dir or os.path.join(self.output_dir, f"__cache_{self.dataset_name}__")
        os.makedirs(self.cache_dir, exist_ok=True)



    def _is_cache_valid(self, cache_file: str, video_path: str) -> bool:
        """Checks whether the cache file exists and matches current frame_stride and video mtime."""
        if not os.path.exists(cache_file):
            return False

        try:
            # Inspect Parquet metadata header without reading actual data rows
            parquet_file = pq.ParquetFile(cache_file)
            raw_meta = parquet_file.metadata.metadata
            
            if b"analyzer_meta" not in raw_meta:
                return False

            meta = json.loads(raw_meta[b"analyzer_meta"].decode("utf-8"))
            
            # Source video checks
            current_mtime = os.path.getmtime(video_path)
            current_size = os.path.getsize(video_path)

            if meta.get("frame_stride") != self.frame_stride:
                return False
            if meta.get("mtime") != current_mtime:
                return False
            if meta.get("size") != current_size:
                return False

            return True
        except Exception:
            return False


    def _parse_dataset(self) -> dict[str, np.ndarray]:
        """
        Extracts facial metrics frame-by-frame for each video and writes feature matrices to disk as Parquet files via Polars.
        Returns light metadata (file path, fps, frame counts).
        """
        video_files = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    video_files.append(os.path.join(root, file))

        total_videos = len(video_files)
        parsed_metadata = {}

        for video_id, video_path in enumerate(video_files):
            progress_bar = f"|{'█' * int(20 * (video_id + 1) / total_videos):<20}| {(video_id + 1) / total_videos * 100:.1f}% [{video_id + 1}/{total_videos}]"
            print(f"Processing {self.dataset_name.upper()} {progress_bar}", end='\r')

            video_name = os.path.basename(video_path)
            cache_file = os.path.join(self.cache_dir, f"{video_name}.parquet")

            if self._is_cache_valid(cache_file, video_path):
                frame_count = pl.scan_parquet(cache_file).select(pl.len()).collect().item()
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                fps = 30 if fps <= 0 or np.isnan(fps) else fps
                cap.release()

                parsed_metadata[video_name] = {
                    "parquet_path": cache_file,
                    "fps": fps,
                    "frame_count": frame_count,
                    "frame_range": (0, (frame_count - 1) * self.frame_stride)
                }
                continue

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = 30 if fps <= 0 or np.isnan(fps) else fps

            matrix_buffer = []
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                row = np.empty(len(FEATURE_NAMES), dtype=np.float32)
                success = self.extract_frame_features(frame, row)
                if success: matrix_buffer.append(row)

                frame_idx += self.frame_stride
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)  # Skip frames

            cap.release()

            if matrix_buffer:
                matrix_np = np.array(matrix_buffer, dtype=np.float32)
                df = pl.DataFrame(matrix_np, schema=FEATURE_NAMES)

                arrow_table = df.to_arrow()
                custom_meta = {
                    "frame_stride": self.frame_stride,
                    "mtime": os.path.getmtime(video_path),
                    "size": os.path.getsize(video_path)
                }

                existing_meta = arrow_table.schema.metadata or {}
                combined_meta = {**existing_meta, b"analyzer_meta": json.dumps(custom_meta).encode("utf-8")}

                arrow_table = arrow_table.replace_schema_metadata(combined_meta)
                pq.write_table(arrow_table, cache_file, compression="snappy") # Write to parquet for efficient storage and retrieval

                parsed_metadata[video_name] = {
                    "parquet_path": cache_file,
                    "fps": fps,
                    "frame_count": matrix_np.shape[0],
                    "frame_range": (0, frame_idx - self.frame_stride)
                }

        print()
        return parsed_metadata


    def load_video_matrix(self, video_name: str, columns: Optional[List[str]] = None) -> np.ndarray:
        """Loads a single video's matrix from disk."""
        parquet_path = self.data[video_name]["parquet_path"]
        df = pl.read_parquet(parquet_path, columns=columns)
        return df.to_numpy()


    def load_video_lazy(self, video_name: str) -> pl.LazyFrame:
        """Returns a Polars LazyFrame for zero-copy queries and out-of-core operations."""
        parquet_path = self.data[video_name]["parquet_path"]
        return pl.scan_parquet(parquet_path)


    def enumerate_data(self) -> List[Tuple[int, Tuple[str, Tuple[int, int]]]]:
        """Enumerate the parsed dataset, yielding tuples of (index, (video_name, frame_range))."""
        return [(index, (v_name, meta["frame_range"])) for index, (v_name, meta) in enumerate(self.data.items())]


    def display_dataset_summary(self, save_csv: bool = False) -> dict:
        """Display and optionally save a summary of the dataset metrics for all videos."""
        all_numeric_chunks = [self.load_video_matrix(v_name, columns=self.numeric_names) for v_name in self.data.keys()]
        concatenated_data = np.vstack(all_numeric_chunks) if all_numeric_chunks else np.empty((0, len(self.numeric_indices)))

        stats = {}
        print(f"\n================ GLOBAL VIDEO DATASET SUMMARY: {self.dataset_name} ================")
        print(f"{'Feature':<25} | {'Min':<8} | {'Max':<8} | {'Mean':<8} | {'Median':<8} | {'Std':<8}")
        print("-" * 75)


        for idx, name in enumerate(self.numeric_indices):
            vals = concatenated_data[:, idx]
            clean_vals = vals[~np.isnan(vals)]

            if len(clean_vals) > 0:
                s = {
                    "min": float(np.min(clean_vals)),
                    "max": float(np.max(clean_vals)),
                    "mean": float(np.mean(clean_vals)),
                    "median": float(np.median(clean_vals)),
                    "std": float(np.std(clean_vals))
                }
            else:
                s = {"min": np.nan, "max": np.nan, "mean": np.nan, "median": np.nan, "std": np.nan}

            stats[name] = s
            print(f"{name:<25} | {s['min']:<8.3f} | {s['max']:<8.3f} | {s['mean']:<8.3f} | {s['median']:<8.3f} | {s['std']:<8.3f}")

        if save_csv:
            csv_path = os.path.join(self.output_dir, f"global_video_summary_{self.dataset_name}.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Feature", "Min", "Max", "Mean", "Median", "Std"])
                for feature_name, s in stats.items():
                    writer.writerow([feature_name, s["min"], s["max"], s["mean"], s["median"], s["std"]])
            print(f"\nSummary statistics saved to {csv_path}")

        return stats
    

    def display_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Display summary statistics for a specific video or a specific frame within that video."""
        parsed_metadata = self.data
        if item_id < 0 or item_id >= len(parsed_metadata):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(parsed_metadata)} items.")

        video_name = list(parsed_metadata.keys())[item_id]
        video_matrix = self.load_video_matrix(video_name)

        if frame_id is not None:
            if frame_id < 0 or frame_id >= video_matrix.shape[0]:
                raise IndexError(f"Frame ID {frame_id} is out of bounds for video '{video_name}' with {video_matrix.shape[0]} frames.")
            row = video_matrix[frame_id]
            print(f"\n================ VIDEO FRAME STATS [{item_id}] ({video_name}) | Frame {frame_id} ================")
            frame_stats = {}
            for i, feature in enumerate(FEATURE_NAMES):
                value = row[i]
                frame_stats[feature] = value
                print(f"{feature:<25}: {value:<15}" if not np.isnan(value) else f"{feature:<25}: NaN")
            return frame_stats
        
        else:
            print(f"\n================ VIDEO STATS [{item_id}]: {video_name} ({len(video_matrix)} frames) ================")
            numeric_matrix = self.load_video_matrix(video_name, columns=self.numeric_names)
            summary_stats = {}

            print(f"{'Feature':<25} | {'Min':<8} | {'Max':<8} | {'Mean':<8} | {'Median':<8} | {'Std':<8}")
            print("-" * 75)
            for i, feature in enumerate(self.numeric_names):
                vals = numeric_matrix[:, i]
                clean_vals = vals[~np.isnan(vals)]
                if len(clean_vals) > 0:
                    s = {
                        "min": float(np.min(clean_vals)),
                        "max": float(np.max(clean_vals)),
                        "mean": float(np.mean(clean_vals)),
                        "median": float(np.median(clean_vals)),
                        "std": float(np.std(clean_vals))
                    }
                else:
                    s = {"min": np.nan, "max": np.nan, "mean": np.nan, "median": np.nan, "std": np.nan}

                summary_stats[feature] = s
                print(f"{feature:<25} | {s['min']:<8.3f} | {s['max']:<8.3f} | {s['mean']:<8.3f} | {s['median']:<8.3f} | {s['std']:<8.3f}")

            return summary_stats


    def save_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Save summary statistics for a specific video or a specific frame within that video to disk."""
        stats = self.display_item_stats(item_id, frame_id)
        video_name = list(self.data.keys())[item_id]
        
        filename = f"stats_video_{item_id}_{video_name}_f{frame_id}.csv" if frame_id is not None else f"stats_video_{item_id}_{video_name}.csv"
        csv_path = os.path.join(self.output_dir, filename)
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            if frame_id is not None:
                writer.writerow(["Feature", "Value"])
                for k, v in stats.items():
                    writer.writerow([k, v])
            else:
                writer.writerow(["Feature", "Min", "Max", "Mean", "Median", "Std"])
                for k, s in stats.items():
                    writer.writerow([k, s["min"], s["max"], s["mean"], s["median"], s["std"]])
                    
        print(f"Video stats saved to {csv_path}")
        return stats


    def save_dataset_plots(self, output_folder: Optional[str] = None):
        """Generate and save dataset-wide distribution plots for the extracted metrics across all videos."""
        target_dir = output_folder or os.path.join(self.output_dir, f"plots_videos_{self.dataset_name}")
        os.makedirs(target_dir, exist_ok=True)

        all_matrices = [self.load_video_matrix(v_name) for v_name in self.data.keys()]
        concatenated_matrix = np.vstack(all_matrices) if all_matrices else np.empty((0, len(self.numeric_indices)))
        groups = self._build_feature_groups(concatenated_matrix)

        # Mouth Press & Lip Aperture (Side-by-side)
        stats_utils.plot_grouped_violin_panels(
            grouped_data=[groups["mouth_press"], groups["lip_aperture"]],
            title=f"Global Video: Mouth Press & Lip Aperture Metrics - {self.dataset_name}",
            save_path=os.path.join(target_dir, "global_violin_mouth_and_lips.png")
        )

        # Eye Angle, Eye Distance, and Head Pose (Side-by-side triplet)
        stats_utils.plot_grouped_violin_panels(
            grouped_data=[groups["eye_angle"], groups["eye_distance"], groups["head_pose"]],
            title=f"Global Video: Gaze & Head Pose Metrics - {self.dataset_name}",
            save_path=os.path.join(target_dir, "global_violin_eyes_and_pose.png")
        )

        # Categorical Eye Directions
        eye_dirs = np.concatenate([
            np.concatenate([
                self.load_video_matrix(v_name, columns=["left_eye_direction"]).flatten(),
                self.load_video_matrix(v_name, columns=["right_eye_direction"]).flatten()
            ])
            for v_name in self.data.keys()
        ])
        stats_utils.plot_categorical_histogram(
            eye_dirs,
            title=f"Global Video: Eye Direction Distribution - {self.dataset_name}",
            save_path=os.path.join(target_dir, "global_eye_direction_histogram.png")
        )

        # Global Correlation Matrix Heatmap
        concatenated_numeric = concatenated_matrix[:, self.numeric_indices].astype(float)
        stats_utils.plot_correlation_matrix(
            concatenated_numeric,
            feature_names=self.numeric_names,
            title=f"Global Correlation Matrix - {self.dataset_name}",
            save_path=os.path.join(target_dir, "global_correlation_matrix.png")
        )
        print(f"Global dataset plots saved to: {target_dir}")


    def save_item_plots(self, item_id: int, frame_id: Optional[int] = None, output_folder: Optional[str] = None):
        """Generate and save plots for a specific video or a specific frame within that video."""
        target_dir = output_folder or os.path.join(self.output_dir, f"video_{item_id}_{self.dataset_name}")
        os.makedirs(target_dir, exist_ok=True)

        parsed_metadata = self.data
        if item_id < 0 or item_id >= len(parsed_metadata):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(parsed_metadata)} items.")

        video_name = list(parsed_metadata.keys())[item_id]
        meta = parsed_metadata[video_name]
        video_matrix = self.load_video_matrix(video_name)
        fps = meta["fps"]
        
        time_sec = (np.arange(len(video_matrix)) * self.frame_stride) / fps
        eye_dir_series = video_matrix[:, FeatureIndex.LEFT_EYE_DIRECTION].astype(float)

        subgroups = self._build_feature_groups(video_matrix)

        lip_bite_group = [subgroups["mouth_press"], subgroups["lip_aperture"]]
        eye_pose_group = [subgroups["eye_angle"], subgroups["eye_distance"], subgroups["head_pose"]]

        # Lip Bite Metrics
        stats_utils.plot_stacked(
            subplots_data=lip_bite_group,
            indices=time_sec,
            plot_type="time_series",
            title=f"{video_name} - {self.dataset_name}: Lip Bite Metrics",
            xlabel="Time (s)",
            save_path=os.path.join(target_dir, f"{video_name}_lip_bite.png")
        )

        # Eye Pose Metrics
        stats_utils.plot_stacked_shaded_timeseries(
            subplots_data=eye_pose_group,
            categorical_series=eye_dir_series,
            indices=time_sec,
            title=f"{video_name} - {self.dataset_name}: Eye Pose Metrics",
            xlabel="Time (s)",
            save_path=os.path.join(target_dir, f"{video_name}_eye_pose.png")
        )
        print(f"Time-series plots for video '{video_name}' [ID: {item_id}] saved to: {target_dir}")
