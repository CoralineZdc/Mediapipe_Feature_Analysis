"""
app/reviewer_app.py
-------------------
Streamlit dashboard for interactive signal review and extracted event playback.
"""

from pathlib import Path
import streamlit as st

from src.data.analyzer import DatasetManager
from src.detection.pipeline import FeatureAnalysisPipeline
from src.visualization.signal_plots import build_interactive_plotly_dashboard
from src.utils.file_utils import get_project_root

st.set_page_config(
    page_title="Feature Analysis Reviewer App",
    page_icon="🔍",
    layout="wide"
)

def main():
    st.title("🔍 Feature Analysis & Anomaly Reviewer")
    st.markdown("Interactive inspection tool for lip biting, posture shifts, and dissociation events.")

    project_root = get_project_root()
    default_config = project_root / "configs" / "pipeline_config.yaml"

    # Sidebar Config Setup
    st.sidebar.header("Pipeline Configuration")
    config_path_input = st.sidebar.text_input("Config Path", str(default_config))

    st.sidebar.header("Input Paths")
    video_path_input = st.sidebar.text_input("Source Video Path (.mp4)")
    parquet_path_input = st.sidebar.text_input("Feature Parquet Path (.parquet)")
    output_dir_input = st.sidebar.text_input("Output Directory", str(project_root / "output"))

    run_pipeline = st.sidebar.button("🚀 Run Pipeline Analysis", type="primary")

    if run_pipeline:
        if not video_path_input or not parquet_path_input:
            st.error("Please specify both video and feature Parquet paths in the sidebar.")
            return

        with st.spinner("Processing video and executing detection pipeline..."):
            try:
                pipeline = FeatureAnalysisPipeline(config_path_input)
                summary = pipeline.process_video(
                    parquet_path=parquet_path_input,
                    video_path=video_path_input,
                    output_dir=output_dir_input
                )
                st.session_state["pipeline_summary"] = summary
                st.session_state["output_dir"] = output_dir_input
                st.session_state["parquet_path"] = parquet_path_input
                st.session_state["video_path"] = video_path_input
                st.success("Pipeline analysis completed successfully!")
            except Exception as e:
                st.error(f"Error running pipeline: {e}")

    # Display Results if Available
    if "pipeline_summary" in st.session_state:
        summary = st.session_state["pipeline_summary"]

        # Tabs Layout
        tab_signals, tab_events, tab_raw = st.tabs(["📈 Signal Inspection", "🎬 Extracted Events", "📊 Raw Metrics"])

        with tab_signals:
            st.subheader("Interactive Signal Timeline")
            fig = build_interactive_plotly_dashboard(
                scores_dict=summary["scores"],
                fused_scores=summary["fused_scores"],
                fps=summary["video_metadata"]["fps"],
                events=summary.get("events", [])
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab_events:
            events = summary.get("events", [])
            st.subheader(f"Extracted Peak Events ({len(events)})")

            if not events:
                st.info("No anomaly events triggered above threshold.")
            else:
                col1, col2 = st.columns([1, 1])
                for idx, ev in enumerate(events):
                    target_col = col1 if idx % 2 == 0 else col2
                    with target_col:
                        st.markdown(f"### Event #{ev['event_id']}")
                        st.write(f"**Time:** {ev['start_sec']:.2f}s – {ev['end_sec']:.2f}s (Duration: {ev['duration_sec']:.2f}s)")
                        st.write(f"**Peak Anomaly Score:** {ev['max_score']:.3f}")

                        clip_path = Path(ev.get("clip_path", ""))
                        if clip_path.exists():
                            st.video(str(clip_path))
                        else:
                            st.warning(f"Clip file missing at: {clip_path}")
                        st.divider()

        with tab_raw:
            st.subheader("Parquet Dataset Viewer")
            dataset = DatasetManager(st.session_state["parquet_path"])
            st.dataframe(dataset.df.head(200), use_container_width=True)

if __name__ == "__main__":
    main()