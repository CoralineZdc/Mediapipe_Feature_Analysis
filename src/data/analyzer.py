import os
import csv
import json
from typing import Any, List, Optional, Tuple, Dict, Union
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from enum import IntEnum
from abc import ABC, abstractmethod
import cv2
from pathlib import Path

import src.data.extractor as extractor
import src.features.metrics as metrics
import src.visualization.signal_plots as signal_plots


class DatasetManager:
    """Load one extracted feature Parquet file in the pipeline's canonical order."""

    def __init__(self, parquet_path: Union[str, Path]):
        self.parquet_path = Path(parquet_path).resolve()
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Feature Parquet file not found: {self.parquet_path}")

        self.df = pl.read_parquet(self.parquet_path)
        missing = [name for name in FEATURE_NAMES if name not in self.df.columns]
        if missing:
            raise ValueError(
                f"Feature Parquet file is missing required columns: {', '.join(missing)}"
            )

    def get_feature_matrix(self) -> np.ndarray:
        """Return all facial features as a float matrix in ``FeatureIndex`` order."""
        values = self.df.select(FEATURE_NAMES).to_numpy()
        for index in CATEGORICAL_INDICES:
            column = values[:, int(index)]
            values[:, int(index)] = [
                DIRECTION_CODES.get(value.lower(), np.nan)
                if isinstance(value, str) else (np.nan if value is None else value)
                for value in column
            ]
        return np.asarray(values, dtype=np.float32)

    def compute_velocity_matrix(self) -> np.ndarray:
        """Return first temporal derivatives for the numeric feature columns."""
        matrix = self.get_feature_matrix()[:, NUMERIC_INDICES]
        if matrix.shape[0] == 0:
            return np.empty((0, len(NUMERIC_INDICES)), dtype=np.float32)
        if matrix.shape[0] == 1:
            return np.zeros_like(matrix, dtype=np.float32)

        filled = matrix.astype(np.float64, copy=True)
        for column_index in range(filled.shape[1]):
            column = filled[:, column_index]
            valid = np.isfinite(column)
            if not np.any(valid):
                filled[:, column_index] = 0.0
            elif not np.all(valid):
                positions = np.arange(len(column))
                column[~valid] = np.interp(positions[~valid], positions[valid], column[valid])

        return np.gradient(filled, axis=0).astype(np.float32)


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
CATEGORICAL_INDICES = [FeatureIndex.LEFT_EYE_DIRECTION, FeatureIndex.RIGHT_EYE_DIRECTION]
NUMERIC_INDICES = [i for i in range(len(FEATURE_NAMES)) if i not in CATEGORICAL_INDICES]
DIRECTION_CODES = {"center": 0.0, "down": 1.0, "up": 2.0, "left": 3.0, "right": 4.0}


class BaseDatasetAnalyzer(ABC):
    """Abstract base class establishing shared data access, metric evaluation, 
    table formatting, and plotting helpers across dataset modalities."""

    def __init__(
        self, 
        data_dir: str, 
        output_dir: str, 
        log: bool = False, 
        summary: bool = False, 
        plot: bool = False
    ):
        self.data_dir = Path(data_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.log = log
        self.dataset_name = self.data_dir.name

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.numeric_indices = [i for i in range(len(FEATURE_NAMES)) if i not in CATEGORICAL_INDICES]
        self.numeric_names = [FEATURE_NAMES[i] for i in self.numeric_indices]
        self._data: Optional[Union[Tuple[List[str], np.ndarray], Dict[str, Dict[str, Any]]]] = None

        self.detector = extractor.get_global_detector()

        if summary: 
            self.display_dataset_summary(save_csv=True)
        if plot: 
            self.save_dataset_plots()


    @property
    def data(self) -> Union[Tuple[List[str], np.ndarray], Dict[str, Dict[str, Any]]]:
        """Lazy-loading proxy to ensure parsing happens once across subclasses."""
        if self._data is None:
            self._data = self._parse_dataset()
        assert self._data is not None
        return self._data


    # -----------------------------------------------------------------
    # ABSTRACT INTERFACES
    # -----------------------------------------------------------------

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
    def save_dataset_plots(self, output_folder: Optional[str] = None):
        """Generate and save dataset-wide distribution plots."""
        pass

    @abstractmethod
    def save_item_plots(self, item_id: int, frame_id: Optional[int] = None, output_folder: Optional[str] = None):
        """Generate and save plots for a specific item."""
        pass

    @abstractmethod
    def _get_item_matrix(self, item_id: int) -> np.ndarray:
        """Retrieve full numeric 2D feature matrix for a specific item index."""
        pass

    @abstractmethod
    def _get_item_name(self, item_id: int) -> str:
        """Retrieve identifier/file name for a specific item index."""
        pass

    # -----------------------------------------------------------------
    # SHARED UTILITIES & DRY HELPERS
    # -----------------------------------------------------------------

    def extract_frame_features(self, image: np.ndarray, output_array: np.ndarray) -> bool:
        """Extracts facial metrics from a single frame and populates a float array."""
        result = self.detector.process(image)

        if result is None or getattr(result, "landmarks_np", None) is None or result.landmarks_np is None or len(result.landmarks_np) == 0:
            output_array.fill(np.nan)
            return False

        nose_length = metrics.compute_nose_length(result.landmarks_np, shape=image.shape)
        h_lip, v_lip = metrics.compute_lip_aperture(
            result.landmarks_np, shape=image.shape, nose_length=nose_length
        )
        pitch, yaw, roll = metrics.compute_head_pose(result.landmarks_np, image.shape)

        angle_l, dir_l, dist_l = metrics.compute_eye_angle(result.landmarks_np, image.shape, left=True)
        angle_r, dir_r, dist_r = metrics.compute_eye_angle(result.landmarks_np, image.shape, left=False)

        output_array[FeatureIndex.HORIZONTAL_LIP_APERTURE] = h_lip
        output_array[FeatureIndex.VERTICAL_LIP_APERTURE] = v_lip
        output_array[FeatureIndex.PITCH] = pitch
        output_array[FeatureIndex.YAW] = yaw
        output_array[FeatureIndex.ROLL] = roll
        output_array[FeatureIndex.LEFT_EYE_ANGLE] = angle_l
        output_array[FeatureIndex.LEFT_EYE_DIRECTION] = DIRECTION_CODES.get(dir_l or "", np.nan)
        output_array[FeatureIndex.LEFT_EYE_DISTANCE] = dist_l
        output_array[FeatureIndex.RIGHT_EYE_ANGLE] = angle_r
        output_array[FeatureIndex.RIGHT_EYE_DIRECTION] = DIRECTION_CODES.get(dir_r or "", np.nan)
        output_array[FeatureIndex.RIGHT_EYE_DISTANCE] = dist_r

        blendshapes = getattr(result, "blendshapes", {}) or {}
        output_array[FeatureIndex.MOUTH_PRESS_LEFT] = blendshapes.get("mouthPressLeft", 0.0)
        output_array[FeatureIndex.MOUTH_PRESS_RIGHT] = blendshapes.get("mouthPressRight", 0.0)
        return True


    @staticmethod
    def _compute_numeric_stats(
            data: Union[np.ndarray, pl.LazyFrame], 
            feature_names: List[str]
        ) -> Dict[str, Dict[str, float]]:
        """Utility method to compute summary metrics data."""
        if isinstance(data, pl.LazyFrame):
            exprs = []
            for name in feature_names:
                col = pl.col(name)
                exprs.extend([
                    col.min().alias(f"{name}_min"),
                    col.max().alias(f"{name}_max"),
                    col.mean().alias(f"{name}_mean"),
                    col.median().alias(f"{name}_median"),
                    col.std().alias(f"{name}_std"),
                ])
            res = data.select(exprs).collect()

            return {
                name: {
                    "min": float(res[f"{name}_min"][0]),
                    "max": float(res[f"{name}_max"][0]),
                    "mean": float(res[f"{name}_mean"][0]),
                    "median": float(res[f"{name}_median"][0]),
                    "std": float(res[f"{name}_std"][0]),
                }
                for name in feature_names
            }

        stats = {}
        for idx, name in enumerate(feature_names):
            vals = data[:, idx].astype(float)
            clean_vals = vals[~np.isnan(vals)]

            if clean_vals.size > 0:
                stats[name] = {
                    "min": float(np.min(clean_vals)),
                    "max": float(np.max(clean_vals)),
                    "mean": float(np.mean(clean_vals)),
                    "median": float(np.median(clean_vals)),
                    "std": float(np.std(clean_vals))
                }
            else:
                stats[name] = {k: np.nan for k in ("min", "max", "mean", "median", "std")}
                
        return stats


    @staticmethod
    def _print_stats_table(title: str, stats: Dict[str, Any], is_single_frame: bool = False) -> None:
        """Standardized tabular console printing."""
        print(f"\n================ {title} ================")
        if is_single_frame:
            print(f"{'Feature':<25} | {'Value':<15}")
            print("-" * 45)
            for k, v in stats.items():
                val_str = f"{v:<15.3f}" if isinstance(v, (int, float)) and not np.isnan(v) else f"{str(v):<15}"
                print(f"{k:<25}: {val_str}")
        else:
            print(f"{'Feature':<25} | {'Min':<8} | {'Max':<8} | {'Mean':<8} | {'Median':<8} | {'Std':<8}")
            print("-" * 75)
            for k, s in stats.items():
                print(
                    f"{k:<25} | {s['min']:<8.3f} | {s['max']:<8.3f} | "
                    f"{s['mean']:<8.3f} | {s['median']:<8.3f} | {s['std']:<8.3f}"
                )


    @staticmethod
    def _export_stats_to_csv(stats: dict, filepath: Path, is_single_frame: bool = False):
        """Standardized CSV exporter for summary and single-item statistics."""
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            if is_single_frame:
                writer.writerow(["Feature", "Value"])
                writer.writerows([[k, v] for k, v in stats.items()])
            else:
                writer.writerow(["Feature", "Min", "Max", "Mean", "Median", "Std"])
                writer.writerows([[k, s["min"], s["max"], s["mean"], s["median"], s["std"]] for k, s in stats.items()])
        print(f"Stats saved to {filepath}")


    def save_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Generic, unified saver for item and frame statistics."""
        stats = self.display_item_stats(item_id, frame_id)
        item_name = self._get_item_name(item_id)
        suffix = f"_f{frame_id}" if frame_id is not None else ""
        csv_path = self.output_dir / f"stats_item_{item_id}_{item_name}{suffix}.csv"

        is_single_frame = frame_id is not None or not isinstance(next(iter(stats.values())), dict)
        self._export_stats_to_csv(stats, csv_path, is_single_frame=is_single_frame)
        return stats


    @staticmethod
    def _build_feature_groups(dataset_matrix: np.ndarray) -> dict:
        """Helper method to group dataset columns into homogeneous metric sets."""
        def get_clean(idx: int) -> np.ndarray:
            if dataset_matrix.shape[-1] == len(FEATURE_NAMES):
                col_idx = idx
            else:
                col_idx = [i for i in range(len(FEATURE_NAMES)) if i not in CATEGORICAL_INDICES].index(idx)

            if dataset_matrix.ndim == 1:
                arr = np.array([dataset_matrix[col_idx]], dtype=float)
            else:
                arr = dataset_matrix[:, col_idx].astype(float)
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


class ImageDatasetAnalyzer(BaseDatasetAnalyzer):
    """Process static image datasets, extracting facial metrics from each image and saving results."""

    def __init__(self, data_dir: str, output_dir: str, histogram_bins: int = 10, **kwargs):
        self.histogram_bins = histogram_bins
        super().__init__(data_dir, output_dir, **kwargs)


    def _parse_dataset(self) -> tuple[list[str], np.ndarray]:
        """Extracts facial metrics from each image in the dataset and returns a structured array."""
        image_files = [p for p in self.data_dir.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        total_images = len(image_files)
        matrix_buffer = np.full((total_images, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
        valid_identifiers = []
        row_idx = 0

        frame_buffer = np.empty(len(FEATURE_NAMES), dtype=np.float32)

        for i, image_path in enumerate(image_files):
            progress_bar = f"|{'█' * int(20 * (i + 1) / total_images):<20}| {(i + 1) / total_images * 100:.1f}% [{i + 1}/{total_images}]"
            print(f"Processing {self.dataset_name.upper()} {progress_bar}", end='\r')
            image = extractor.read_image(image_path)
            if self.extract_frame_features(image, frame_buffer):
                matrix_buffer[row_idx] = frame_buffer
                valid_identifiers.append(image_path.name)
                row_idx += 1
        print()
        return valid_identifiers, matrix_buffer[:row_idx]


    def _get_item_name(self, item_id: int) -> str:
        identifiers, _ = self.data
        if item_id < 0 or item_id >= len(identifiers):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(identifiers)} items.")
        return identifiers[item_id]


    def _get_item_matrix(self, item_id: int) -> np.ndarray:
        identifiers, dataset_matrix = self.data
        if item_id < 0 or item_id >= len(identifiers):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(identifiers)} items.")
        return dataset_matrix[item_id : item_id + 1]


    def enumerate_data(self) -> List[Tuple[int, str]]:
        """Enumerate the parsed dataset, yielding tuples of (index, image_name)."""
        identifiers, _ = self.data
        return list(enumerate(identifiers))

    
    def display_dataset_summary(self, save_csv: bool = False) -> dict:
        """Display and optionally save a summary of the dataset metrics."""
        _, dataset_matrix = self.data
        numeric_data = dataset_matrix[:, self.numeric_indices].astype(float)
        stats = self._compute_numeric_stats(numeric_data, self.numeric_names)
        self._print_stats_table(f"DATASET SUMMARY: {self.dataset_name}", stats)

        if save_csv:
            self._export_stats_to_csv(stats, self.output_dir / f"summary_{self.dataset_name}.csv", is_single_frame=False)

        return stats
    

    def display_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Display summary statistics for a specific image."""
        if frame_id is not None: print("[Warning] --frame_id is ignored in 'image' mode.")

        item_name = self._get_item_name(item_id)
        matrix = self._get_item_matrix(item_id)
        row = matrix[0] if matrix.ndim > 1 else matrix
        stats = {feature: row[i] for i, feature in enumerate(FEATURE_NAMES)}
        self._print_stats_table(f"IMAGE STATS [{item_id}]: {item_name}", stats, is_single_frame=True)
        return stats


    def save_dataset_plots(self, output_folder: Optional[str] = None) -> None:
        """Generate and save dataset-wide distribution plots for the extracted metrics."""
        target_dir = Path(output_folder) if output_folder else self.output_dir / f"plots_dataset_{self.dataset_name}"
        target_dir.mkdir(parents=True, exist_ok=True)
        _, dataset_matrix = self.data

        groups = self._build_feature_groups(dataset_matrix)

        signal_plots.plot_grouped_violin_panels(
            grouped_data=[groups["mouth_press"], groups["lip_aperture"]],
            title=f"Mouth Press & Lip Aperture Metrics - {self.dataset_name}",
            save_path=target_dir / "violin_mouth_and_lips.png",
        )

        signal_plots.plot_grouped_violin_panels(
            grouped_data=[groups["eye_angle"], groups["eye_distance"], groups["head_pose"]],
            title=f"Gaze & Head Pose Metrics - {self.dataset_name}",
            save_path=target_dir / "violin_eyes_and_pose.png",
        )

        eye_dirs = np.concatenate([
            dataset_matrix[:, FeatureIndex.LEFT_EYE_DIRECTION],
            dataset_matrix[:, FeatureIndex.RIGHT_EYE_DIRECTION],
        ])
        signal_plots.plot_categorical_histogram(
            eye_dirs,
            title=f"Eye Direction Distribution - {self.dataset_name}",
            save_path=target_dir / "eye_direction_histogram.png",
        )

        numeric_matrix = dataset_matrix[:, self.numeric_indices].astype(float)
        signal_plots.plot_correlation_matrix(
            numeric_matrix,
            feature_names=self.numeric_names,
            title=f"Correlation Matrix - {self.dataset_name}",
            save_path=target_dir / "correlation_matrix.png",
        )
        print(f"Global dataset plots saved to: {target_dir}")


    def save_item_plots(self, item_id: int, frame_id: Optional[int] = None, output_folder: Optional[Path] = None):
        """Generate and save plots for a specific image."""
        target_dir = output_folder or self.output_dir / f"plots_images_{self.dataset_name}"
        target_dir.mkdir(parents=True, exist_ok=True)

        item_data = self.display_item_stats(item_id)
        _, dataset_matrix = self.data

        numeric_dict = {name: dataset_matrix[:, self.numeric_indices[i]] for i, name in enumerate(self.numeric_names)}
        pins = {name: item_data[name] for name in self.numeric_names if item_data[name] is not None and not np.isnan(float(item_data[name]))}

        signal_plots.plot_numeric_box_violin(
            numeric_dict,
            title=f"Item [{item_id}] Pinpointed on Global Distribution",
            highlight_points=pins,
            save_path=target_dir / f"pinpointed_item_{item_id}.png"
        )
        print(f"Item plots saved to: {target_dir}")


class VideoDatasetAnalyzer(BaseDatasetAnalyzer):
    """Process video datasets, extracting facial metrics frame-by-frame and storing via Parquet."""

    def __init__(self, data_dir: str, output_dir: str, frame_stride: int = 1, cache_dir: Optional[str] = None, **kwargs):
        self.frame_stride = frame_stride
        super().__init__(data_dir, output_dir, **kwargs)
        self.cache_dir = Path(cache_dir) if cache_dir else self.output_dir / f"__cache_{self.dataset_name}__"
        self.cache_dir.mkdir(parents=True, exist_ok=True)



    def _is_cache_valid(self, cache_file: Path, video_path: Path) -> bool:
        """Checks whether the cache file exists and matches current frame_stride and video mtime."""
        if not cache_file.exists(): return False

        try:
            parquet_file = pq.ParquetFile(cache_file)
            raw_meta = parquet_file.metadata.metadata
            
            if b"analyzer_meta" not in raw_meta: return False

            meta = json.loads(raw_meta[b"analyzer_meta"].decode("utf-8"))
            return (
                meta.get("frame_stride") == self.frame_stride and 
                meta.get("mtime") == video_path.stat().st_mtime and 
                meta.get("size") == video_path.stat().st_size
            )
        except Exception:
            return False


    def _parse_dataset(self) -> Dict[str, Dict[str, Any]]:
        """Parses video dataset and writes per-video matrices to Parquet caches."""
        video_files = [p for p in self.data_dir.rglob('*') if p.suffix.lower() in ('.mp4', '.avi', '.mov', '.mkv')]
        parsed_metadata = {}
        total_videos = len(video_files)

        row_buffer = np.empty(len(FEATURE_NAMES), dtype=np.float32)

        for video_id, video_path in enumerate(video_files):
            progress_bar = f"|{'█' * int(20 * (video_id + 1) / total_videos):<20}| {(video_id + 1) / total_videos * 100:.1f}% [{video_id + 1}/{total_videos}]"
            print(f"Processing {self.dataset_name.upper()} {progress_bar}", end='\r')
            video_name = os.path.basename(video_path)
            cache_file = self.cache_dir / f"{video_name}.parquet"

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
                if not ret: break

                if frame_idx % self.frame_stride == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self.extract_frame_features(frame_rgb, row_buffer)
                    matrix_buffer.append(row_buffer.copy())

                frame_idx += 1

            cap.release()

            if matrix_buffer:
                if matrix_buffer:
                    matrix_np = np.array(matrix_buffer, dtype=np.float32)
                else:
                    matrix_np = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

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


    def _get_item_name(self, item_id: int) -> str:
        keys = list(self.data.keys())
        if item_id < 0 or item_id >= len(keys):
            raise IndexError(f"Item ID {item_id} out of bounds ({len(keys)} items).")
        return keys[item_id]
    

    def _get_item_matrix(self, item_id: int) -> np.ndarray:
        video_name = self._get_item_name(item_id)
        return self.load_video_matrix(video_name)
    

    def load_video_matrix(self, video_name: str, columns: Optional[List[str]] = None) -> np.ndarray:
        """Loads a single video's matrix from disk."""
        parquet_path = self.data[video_name]["parquet_path"]
        df = pl.read_parquet(parquet_path, columns=columns)
        return df.to_numpy()


    def load_video_lazy(self, video_name: str) -> pl.LazyFrame:
        """Returns a Polars LazyFrame for zero-copy queries and out-of-core operations."""
        parquet_path = self.data[video_name]["parquet_path"]
        return pl.scan_parquet(parquet_path)


    def load_all_videos_lazy(self) -> pl.LazyFrame:
        """Returns a concatenated Polars LazyFrame for all videos in the dataset."""
        paths = [meta["parquet_path"] for meta in self.data.values()]
        return pl.scan_parquet(paths)


    def enumerate_data(self) -> List[Tuple[int, Tuple[str, Tuple[int, int]]]]:
        """Enumerate the parsed dataset, yielding tuples of (index, (video_name, frame_range))."""
        return [(index, (v_name, meta["frame_range"])) for index, (v_name, meta) in enumerate(self.data.items())]



    def time_to_frame_idx(self, item_id: int, time_sec: float) -> tuple[int, int]:
        """Converts a timestamp in seconds to the corresponding row index 
        in the extracted feature matrix, accounting for FPS and frame_stride."""
        video_name = self._get_item_name(item_id)
        meta = self.data[video_name]
        fps = meta["fps"]
        total_frames = meta["frame_count"]

        # Calculate raw video frame index, then adjust for stride
        raw_frame_idx = int(round(time_sec * fps))
        stride_frame_idx = raw_frame_idx // self.frame_stride

        if stride_frame_idx < 0 or stride_frame_idx >= total_frames:
            max_time = (total_frames - 1) * self.frame_stride / fps
            raise ValueError(
                f"Timestamp {time_sec:.2f}s is out of bounds for '{video_name}'. "
                f"Valid time range is 0.0s to {max_time:.2f}s."
            )

        return raw_frame_idx, stride_frame_idx


    def display_item_stats_at_time(self, item_id: int, time_sec: float) -> dict:
        """Display summary statistics for a specific video frame corresponding 
        to a given time in seconds."""
        _, stride_frame_idx = self.time_to_frame_idx(item_id, time_sec)
        return self.display_item_stats(item_id=item_id, frame_id=stride_frame_idx)


    def display_dataset_summary(self, save_csv: bool = False) -> dict:
        """Display and optionally save a summary of the dataset metrics for all videos."""
        stats = self._compute_numeric_stats(self.load_all_videos_lazy(), self.numeric_names)
        self._print_stats_table(f"GLOBAL VIDEO DATASET SUMMARY: {self.dataset_name}", stats)
        if save_csv:
            self._export_stats_to_csv(stats, self.output_dir / f"global_video_summary_{self.dataset_name}.csv", is_single_frame=False)
        return stats
    

    def display_item_stats(self, item_id: int, frame_id: Optional[int] = None) -> dict:
        """Display summary statistics for a specific video or a specific frame within that video."""
        item_name = self._get_item_name(item_id)
        matrix = self._get_item_matrix(item_id)

        if frame_id is not None:
            if frame_id < 0 or frame_id >= matrix.shape[0]:
                raise IndexError(
                    f"Frame ID {frame_id} is out of bounds for '{item_name}' with {matrix.shape[0]} frames."
                )
            row = matrix[frame_id]
            stats = {feature: row[i] for i, feature in enumerate(FEATURE_NAMES)}
            self._print_stats_table(f"ITEM FRAME STATS [{item_id}] ({item_name}) | Frame {frame_id}", stats, is_single_frame=True)
            return stats
        
        numeric_matrix = matrix[:, self.numeric_indices].astype(float)
        stats = self._compute_numeric_stats(numeric_matrix, self.numeric_names)
        self._print_stats_table(
            f"VIDEO STATS [{item_id}]: {item_name} ({len(matrix)} frames)", stats, is_single_frame=False)
        return stats


    def save_dataset_plots(self, output_folder: Optional[str] = None):
        """Generate and save dataset-wide distribution plots for the extracted metrics across all videos."""
        target_dir = Path(output_folder) if output_folder else Path(self.output_dir) / f"plots_videos_{self.dataset_name}"
        target_dir.mkdir(parents=True, exist_ok=True)

        all_lazy = self.load_all_videos_lazy()
        concatenated_numeric = all_lazy.select(self.numeric_names).collect().to_numpy()
        groups = self._build_feature_groups(concatenated_numeric)

        signal_plots.plot_grouped_violin_panels(
            grouped_data=[groups["mouth_press"], groups["lip_aperture"]],
            title=f"Global Video: Mouth Press & Lip Aperture Metrics - {self.dataset_name}",
            save_path=target_dir / "global_violin_mouth_and_lips.png"
        )

        signal_plots.plot_grouped_violin_panels(
            grouped_data=[groups["eye_angle"], groups["eye_distance"], groups["head_pose"]],
            title=f"Global Video: Gaze & Head Pose Metrics - {self.dataset_name}",
            save_path=target_dir / "global_violin_eyes_and_pose.png"
        )

        eye_dirs_df = all_lazy.select(["left_eye_direction", "right_eye_direction"]).collect()
        eye_dirs = np.concatenate([
            eye_dirs_df["left_eye_direction"].to_numpy(),
            eye_dirs_df["right_eye_direction"].to_numpy()
        ])
        signal_plots.plot_categorical_histogram(
            eye_dirs,
            title=f"Global Video: Eye Direction Distribution - {self.dataset_name}",
            save_path=target_dir / "global_eye_direction_histogram.png"
        )

        signal_plots.plot_correlation_matrix(
            concatenated_numeric,
            feature_names=self.numeric_names,
            title=f"Global Correlation Matrix - {self.dataset_name}",
            save_path=target_dir / "global_correlation_matrix.png"
        )
        print(f"Global dataset plots saved to: {target_dir}")


    def save_item_plots(self, item_id: int, frame_id: Optional[int] = None, output_folder: Optional[str] = None):
        """Generate and save plots for a specific video or a specific frame within that video."""
        target_dir = Path(output_folder) if output_folder else Path(self.output_dir) / f"video_{item_id}_{self.dataset_name}"
        target_dir.mkdir(parents=True, exist_ok=True)

        parsed_metadata = self.data
        if item_id < 0 or item_id >= len(parsed_metadata):
            raise IndexError(f"Item ID {item_id} is out of bounds for dataset with {len(parsed_metadata)} items.")

        video_name = self._get_item_name(item_id)
        meta = self.data[video_name]
        video_matrix = self.load_video_matrix(video_name)
        
        time_sec = (np.arange(len(video_matrix)) * self.frame_stride) / meta["fps"]
        eye_dir_series = video_matrix[:, FeatureIndex.LEFT_EYE_DIRECTION].astype(float)
        eye_dir_series = np.where(np.isnan(eye_dir_series), 0.0, eye_dir_series) 
        feature_groups = self._build_feature_groups(video_matrix)

        lip_bite_group = [feature_groups["mouth_press"], feature_groups["lip_aperture"]]
        signal_plots.plot_stacked_shaded_timeseries(
            subplots_data=lip_bite_group,
            categorical_series=None, 
            indices=time_sec,
            title=f"{video_name} - {self.dataset_name}: Lip Bite Metrics",
            xlabel="Time (s)",
            save_path=target_dir / f"{video_name}_lip_bite.png"
        )

        eye_pose_group = [feature_groups["eye_angle"], feature_groups["eye_distance"], feature_groups["head_pose"]]
        signal_plots.plot_stacked_shaded_timeseries(
            subplots_data=eye_pose_group,
            categorical_series=eye_dir_series,
            indices=time_sec,
            title=f"{video_name} - {self.dataset_name}: Eye Pose Metrics",
            xlabel="Time (s)",
            save_path=target_dir / f"{video_name}_eye_pose.png"
        )

        print(f"Time-series plots for video '{video_name}' [ID: {item_id}] saved to: {target_dir}")
