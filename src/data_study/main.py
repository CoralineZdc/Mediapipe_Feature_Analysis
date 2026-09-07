import argparse
from src.data_study.analyzer import ImageDatasetAnalyzer

def build_parser():
    parser = argparse.ArgumentParser(description="Extract MediaPipe facial features using high-performance 2D NumPy matrices.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to input directory or video file.")
    parser.add_argument("--mode", type=str, choices=["image", "video"], default="image", help="Data analysis mode.")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory for output plots and logs.")
    parser.add_argument("--log", action="store_true", help="Save frame-by-frame logs to CSV.")
    parser.add_argument("--summary", action="store_true", help="Save aggregated statistics to CSV.")
    parser.add_argument("--plot", action="store_true", help="Generate and save plots (histograms or temporal curves).")

    # Image options
    parser.add_argument("--histogram_bins", type=int, default=10, help="Number of bins for histograms.")
    
    # Video options
    parser.add_argument("--frame_stride", type=int, default=1, help="Process every N-th frame.")
    
    return parser.parse_args()

def main():
    args = build_parser()

    if args.mode == "image":
        analyzer = ImageDatasetAnalyzer(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            log=args.log,
            summary=args.summary,
            plot=args.plot,
            histogram_bins=args.histogram_bins
        )
    """else:
        analyzer = VideoDatasetAnalyzer(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            save_log=args.save_log,
            save_summary=args.save_summary,
            save_temporal_plots=args.save_temporal_plots,
            show_temporal_plots=args.show_temporal_plots,
            frame_stride=args.frame_stride
        )"""
    analyzer.run()

if __name__ == "__main__":
    main()