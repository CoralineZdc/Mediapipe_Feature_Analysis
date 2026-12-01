"""
Video reading, frame iteration, metadata parsing, and interval slicing.
"""

from pathlib import Path
from typing import Dict, Generator, Optional, Tuple, Union
import cv2
import numpy as np

from src.utils.logging_utils import setup_logger

logger = setup_logger("VideoIO")


def get_video_metadata(video_path: Union[str, Path]) -> Dict[str, Union[int, float]]:
    """
    Retrieves key operational metadata from a video file.

    Parameters:
        video_path : Union[str, Path]
            Path to the target video file.

    Returns:
        Dict[str, Union[int, float]]
            Dictionary containing 'fps', 'frame_count', 'width', 'height', and 'duration_sec'.
    """
    path = Path(video_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = 30.0 if fps <= 0 or np.isnan(fps) else float(fps)

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = frame_count / fps if fps > 0 else 0.0

    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": float(duration_sec),
    }


def frame_generator(
    video_path: Union[str, Path],
    stride: int = 1,
    start_frame: int = 0,
    end_frame: Optional[int] = None
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """
    Generator yielding (frame_index, frame_bgr) from a video file.

    Parameters:
        video_path : Union[str, Path]
            Path to the video file.
        stride : int
            Frame sampling step size (default 1).
        start_frame : int
            Initial frame index to start reading from (default 0).
        end_frame : Optional[int]
            Final frame index to stop reading at (exclusive). Reads to end if None.

    Returns:
        Generator[Tuple[int, np.ndarray], None, None]
            Generator of (absolute_frame_index, frame_image_bgr) tuples.
    """
    path = Path(video_path).resolve()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {path}")

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame

    try:
        while cap.isOpened():
            if end_frame is not None and current_frame >= end_frame:
                break

            ret, frame = cap.read()
            if not ret:
                break

            if (current_frame - start_frame) % stride == 0:
                yield current_frame, frame

            current_frame += 1
    finally:
        cap.release()


def slice_video_interval(
    video_path: Union[str, Path],
    start_frame: int,
    end_frame: int,
    output_path: Union[str, Path],
    codec: str = "mp4v"
) -> Path:
    """
    Slices a frame interval from a video and exports it as a standalone MP4 clip.

    Parameters:
        video_path : Union[str, Path]
            Path to the source video.
        start_frame : int
            Starting frame index (inclusive).
        end_frame : int
            Ending frame index (inclusive).
        output_path : Union[str, Path]
            Destination file path for the sliced clip.
        codec : str
            FourCC code string for encoding (default 'mp4v').

    Returns:
        Path
            Path to the written video clip.
    """
    source_path = Path(video_path).resolve()
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = get_video_metadata(source_path)
    fps = meta["fps"]
    width = int(meta["width"])
    height = int(meta["height"])

    fourcc = cv2.VideoWriter.fourcc(*codec)
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize VideoWriter for path: {out_path}")

    cap = cv2.VideoCapture(str(source_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame
    frames_written = 0

    try:
        while cap.isOpened() and current_frame <= end_frame:
            ret, frame = cap.read()
            if not ret:
                logger.warning(
                    f"Reached EOF prematurely at frame {current_frame} "
                    f"(target end frame: {end_frame})"
                )
                break

            writer.write(frame)
            frames_written += 1
            current_frame += 1
    finally:
        cap.release()
        writer.release()

    logger.info(
        f"Exported clip ({frames_written} frames) to: {out_path.name}"
    )
    return out_path