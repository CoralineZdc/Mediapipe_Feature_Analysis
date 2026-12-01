"""
Master orchestration engine combining Stage 1 Pre-processing, Stage 2 Model
Inference (PyOD, Posture, HMM), and Stage 3 Event Extraction & MP4 Slicing.
"""

from pathlib import Path
from typing import Any, Dict, List, Union
import numpy as np

from src.data.analyzer import DatasetManager, FEATURE_NAMES
from src.data.video_io import get_video_metadata, slice_video_interval
from src.features.baselines import compute_baseline_statistics, find_quietest_window
from src.detection.pyod_engine import LipBitingDetector
from src.detection.posture_engine import PostureGazeDetector
from src.detection.temporal_engine import FreezingDissociationDetector
from src.utils.file_utils import ensure_dir, load_yaml_config, save_json
from src.utils.logging_utils import setup_logger

logger = setup_logger("PipelineOrchestrator")


def sigmoid_score_fusion(
    scores_dict: Dict[str, np.ndarray],
    weights: Dict[str, float],
    bias: float = 0.0,
    temperature: float = 1.0
) -> np.ndarray:
    """
    Fuses multiple detection score streams into a single composite score
    using weighted linear combination and sigmoidal temperature scaling.

    Parameters:
        scores_dict : Dict[str, np.ndarray]
            Dictionary mapping detector names to 1D score arrays.
        weights : Dict[str, float]
            Weights assigned to each detection stream.
        bias : float
            Shift parameter for sigmoidal activation.
        temperature : float
            Scaling factor controlling fusion sensitivity curve.

    Returns:
        np.ndarray
            Fused anomaly probability stream bounded in range [0.0, 1.0].
    """
    first_stream = next(iter(scores_dict.values()))
    num_frames = len(first_stream)
    weighted_sum = np.zeros(num_frames, dtype=np.float64)
    total_weight = sum(weights.values())

    if total_weight <= 0:
        total_weight = 1.0

    for name, stream in scores_dict.items():
        w = weights.get(name, 1.0)
        weighted_sum += w * stream

    normalized_sum = weighted_sum / total_weight
    
    # Sigmoidal activation pass
    fused_scores = 1.0 / (1.0 + np.exp(-(normalized_sum - bias) / max(temperature, 1e-5)))
    return fused_scores.astype(np.float32)


def slice_peak_intervals(
    scores: np.ndarray,
    fps: float,
    threshold: float = 0.65,
    min_event_sec: float = 1.0,
    merge_gap_sec: float = 1.5,
    padding_sec: float = 0.5
) -> List[Dict[str, Union[int, float, str]]]:
    """
    Extracts continuous peak event intervals from a continuous score stream.

    Parameters:
        scores : np.ndarray
            Fused anomaly score array across frames.
        fps : float
            Video frame rate.
        threshold : float
            Activation score cutoff for triggering an event segment.
        min_event_sec : float
            Minimum duration in seconds required to retain an event.
        merge_gap_sec : float
            Maximum time gap between adjacent detections to merge them into one.
        padding_sec : float
            Context padding added to both sides of extracted intervals.

    Returns:
        List[Dict[str, Union[int, float]]]
            List of event dictionaries with start_frame, end_frame, start_sec, end_sec, max_score.
    """
    num_frames = len(scores)
    if num_frames == 0:
        return []

    is_active = scores >= threshold

    # Convert time-based parameters to frame counts
    min_frames = int(min_event_sec * fps)
    merge_frames = int(merge_gap_sec * fps)
    pad_frames = int(padding_sec * fps)

    # Identify initial raw interval spans
    raw_intervals = []
    in_event = False
    start_idx = 0

    for i, active in enumerate(is_active):
        if active and not in_event: # Find frist active frame of a new event
            in_event = True
            start_idx = i
        elif not active and in_event: # Find last active frame of the current event
            in_event = False
            raw_intervals.append((start_idx, i - 1))

    if in_event:
        raw_intervals.append((start_idx, num_frames - 1))

    if not raw_intervals:
        return []

    # Merge nearby event intervals
    merged_intervals = []
    curr_start, curr_end = raw_intervals[0]

    for next_start, next_end in raw_intervals[1:]:
        if next_start - curr_end <= merge_frames:
            curr_end = next_end
        else:
            merged_intervals.append((curr_start, curr_end))
            curr_start, curr_end = next_start, next_end
    merged_intervals.append((curr_start, curr_end))

    # Apply padding, minimum duration check, and format output
    events = []
    for idx, (start, end) in enumerate(merged_intervals):
        if (end - start + 1) < min_frames:
            continue

        padded_start = max(0, start - pad_frames)
        padded_end = min(num_frames - 1, end + pad_frames)
        peak_val = float(np.max(scores[start:end + 1]))

        events.append({
            "event_id": idx + 1,
            "start_frame": int(padded_start),
            "end_frame": int(padded_end),
            "start_sec": float(padded_start / fps),
            "end_sec": float(padded_end / fps),
            "duration_sec": float((padded_end - padded_start + 1) / fps),
            "max_score": peak_val
        })

    return events


class FeatureAnalysisPipeline:
    """
    End-to-end orchestrator running feature extraction, baseline calibration,
    multi-engine anomaly inference, fusion, event slicing, and clip export.
    """

    def __init__(self, config_path: Union[str, Path]):
        self.config_path = Path(config_path).resolve()
        self.config = load_yaml_config(self.config_path)

        # Instantiate inference modules
        pyod_cfg = self.config.get("pyod_engine", {})
        posture_cfg = self.config.get("posture_engine", {})
        temporal_cfg = self.config.get("temporal_engine", {})

        self.lip_detector = LipBitingDetector(
            method=pyod_cfg.get("method", "ecod"),
            contamination=pyod_cfg.get("contamination", 0.05)
        )
        self.posture_detector = PostureGazeDetector(
            pitch_threshold_deg=posture_cfg.get("pitch_threshold_deg", 12.0),
            gaze_distance_weight=posture_cfg.get("gaze_distance_weight", 0.4)
        )
        self.dissociation_detector = FreezingDissociationDetector(
            n_components=temporal_cfg.get("n_components", 2)
        )

    def process_video(
        self,
        parquet_path: Union[str, Path],
        video_path: Union[str, Path],
        output_dir: Union[str, Path]
    ) -> Dict[str, Any]:
        """
        Executes complete pipeline pass for a single video file and its feature Parquet dataset.

        Parameters:
            parquet_path : Union[str, Path]
                Path to the processed Parquet feature dataset.
            video_path : Union[str, Path]
                Path to source MP4 video file.
            output_dir : Union[str, Path]
                Output folder to write extracted clips and JSON event summaries.

        Returns:
            Dict[str, Any]
                Execution metadata and list of sliced events.
        """
        out_dir = ensure_dir(output_dir)
        clips_dir = ensure_dir(out_dir / "clips")

        logger.info(f"Loading parquet dataset: {parquet_path}")
        dataset = DatasetManager(parquet_path)
        feature_matrix = dataset.get_feature_matrix()
        velocity_matrix = dataset.compute_velocity_matrix()

        video_meta = get_video_metadata(video_path)
        fps = video_meta["fps"]

        # Quiet-Window Calibration
        quiet_win_sec = self.config.get("calibration", {}).get("window_seconds", 3.0)
        quiet_win_frames = int(quiet_win_sec * fps)
        start_frame, end_frame = find_quietest_window(velocity_matrix, window_frames=quiet_win_frames)
        
        baseline_stats = compute_baseline_statistics(
            feature_matrix, start_frame, end_frame, FEATURE_NAMES
        )

        # Parallel Model Inference
        logger.info("Executing model inference stages...")
        lip_scores = self.lip_detector.predict_scores(feature_matrix, velocity_matrix)
        posture_scores = self.posture_detector.compute_looking_down_score(feature_matrix, baseline_stats)
        dissociation_scores = self.dissociation_detector.predict_dissociation_score(velocity_matrix)

        scores_dict = {
            "lip_biting": lip_scores,
            "looking_down": posture_scores,
            "dissociation": dissociation_scores
        }

        # Score Fusion
        weights = self.config.get("fusion", {}).get("weights", {
            "lip_biting": 0.4,
            "looking_down": 0.3,
            "dissociation": 0.3
        })
        fused_scores = sigmoid_score_fusion(scores_dict, weights)

        # Event Extraction
        ext_cfg = self.config.get("event_extraction", {})
        events = slice_peak_intervals(
            fused_scores,
            fps=fps,
            threshold=ext_cfg.get("threshold", 0.65),
            min_event_sec=ext_cfg.get("min_event_sec", 1.0),
            merge_gap_sec=ext_cfg.get("merge_gap_sec", 1.5),
            padding_sec=ext_cfg.get("padding_sec", 0.5)
        )

        logger.info(f"Identified {len(events)} event intervals. Slicing MP4 clips...")

        # Automated MP4 Slicing
        exported_events = []
        for event in events:
            clip_name = f"event-{event['event_id']:03d}_frame-{event['start_frame']}-{event['end_frame']}.mp4"
            clip_out_path = clips_dir / clip_name

            slice_video_interval(
                video_path=video_path,
                start_frame=int(event["start_frame"]),
                end_frame=int(event["end_frame"]),
                output_path=clip_out_path
            )

            event["clip_path"] = str(clip_out_path)
            exported_events.append(event)

        summary = {
            "video_metadata": video_meta,
            "calibration_window": {"start_frame": start_frame, "end_frame": end_frame},
            "scores": scores_dict,        
            "fused_scores": fused_scores, 
            "events": exported_events
        }

        save_json(summary, out_dir / "pipeline_summary.json")
        logger.info(f"Pipeline run completed successfully. Output saved to {out_dir}")

        return summary