"""
main.py
-------
CLI Entry Point for the Feature Analysis & Event Extraction Pipeline.
"""

import argparse
from pathlib import Path
import sys

from src.detection.pipeline import FeatureAnalysisPipeline
from src.utils.file_utils import get_project_root
from src.utils.logging_utils import setup_logger

logger = setup_logger("CLI")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Feature Analysis CLI: Extract anomaly events and MP4 clips from video landmarks."
    )
    
    project_root = get_project_root()
    default_config = project_root / "configs" / "pipeline_config.yaml"

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to the input video MP4 file."
    )
    parser.add_argument(
        "--parquet",
        type=str,
        required=True,
        help="Path to the extracted feature Parquet dataset file."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(project_root / "output"),
        help="Output directory to save extracted clips and metadata JSON (default: ./output)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help=f"Path to centralized pipeline YAML config (default: {default_config})."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video).resolve()
    parquet_path = Path(args.parquet).resolve()
    output_dir = Path(args.output).resolve()
    config_path = Path(args.config).resolve()

    if not video_path.exists():
        logger.error(f"Input video path does not exist: {video_path}")
        sys.exit(1)

    if not parquet_path.exists():
        logger.error(f"Input Parquet feature path does not exist: {parquet_path}")
        sys.exit(1)

    if not config_path.exists():
        logger.error(f"Configuration file does not exist: {config_path}")
        sys.exit(1)

    logger.info("Initializing Feature Analysis Pipeline...")
    try:
        pipeline = FeatureAnalysisPipeline(config_path)
        summary = pipeline.process_video(
            parquet_path=parquet_path,
            video_path=video_path,
            output_dir=output_dir
        )
        
        num_events = len(summary.get("events", []))
        logger.info(f"Pipeline executed successfully. Total events extracted: {num_events}")
        logger.info(f"Results written to directory: {output_dir}")

    except Exception as e:
        logger.exception(f"Pipeline execution failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()