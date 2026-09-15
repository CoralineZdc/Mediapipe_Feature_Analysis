import argparse
import sys
from src.data_study.analyzer import ImageDatasetAnalyzer, VideoDatasetAnalyzer


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract and analyze MediaPipe facial metrics using high-performance matrices."
    )
    
    # Core settings
    parser.add_argument("--data_dir", type=str, required=True, help="Path to input dataset directory.")
    parser.add_argument("--mode", type=str, choices=["image", "video"], default="image", help="Data analysis mode.")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory for output plots and CSV logs.")
    
    # Action triggers
    parser.add_argument("--log", action="store_true", help="Enable logging mode.")
    parser.add_argument("--summary", action="store_true", help="Print and save aggregated dataset summary to CSV.")
    parser.add_argument("--plot", action="store_true", help="Generate and save dataset-wide distribution plots.")
    
    # Single Item / Frame Inspect Options
    parser.add_argument("--item_id", type=int, default=None, help="Index of a specific item (image or video) to analyze.")
    parser.add_argument("--frame_id", type=int, default=None, help="Frame index to analyze (Video mode only; requires --item_id).")
    
    # Image options
    parser.add_argument("--histogram_bins", type=int, default=10, help="Number of bins for histograms.")
    
    # Video options
    parser.add_argument("--frame_stride", type=int, default=1, help="Process every N-th frame.")
    parser.add_argument("--cache_dir", type=str, default=None, help="Custom directory path for Parquet cache storage.")

    return parser.parse_args()


def main():
    args = build_parser()

    # 1. Instantiate the appropriate analyzer
    if args.mode == "image":
        analyzer = ImageDatasetAnalyzer(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            log=args.log,
            summary=args.summary,
            plot=args.plot,
            histogram_bins=args.histogram_bins
        )
    else:
        analyzer = VideoDatasetAnalyzer(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            log=args.log,
            summary=args.summary,
            plot=args.plot,
            frame_stride=args.frame_stride,
            cache_dir=args.cache_dir
        )

    # 2. Dataset-wide operations
    if args.summary:
        analyzer.display_dataset_summary(save_csv=True)

    if args.plot:
        analyzer.save_dataset_plots()

    # 3. Item-level operations (if item_id is provided)
    if args.item_id is not None:
        if args.mode == "image" and args.frame_id is not None:
            print("[Warning] --frame_id is ignored in 'image' mode.", file=sys.stderr)

        analyzer.save_item_stats(item_id=args.item_id, frame_id=args.frame_id)
        analyzer.save_item_plots(item_id=args.item_id, frame_id=args.frame_id)


if __name__ == "__main__":
    main()