import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional, Union, Sequence, List, Dict
import seaborn as sns
import pandas as pd


# Color mapping for categorical Eye Directions
EYE_DIR_COLORS = {
    "center": "#e0e0e0",       # Neutral gray
    "down": "#ff9999",         # Soft red/coral
    "up": "#99ccff",           # Soft blue
    "left": "#99ff99",         # Soft green
    "right": "#ffcc99",        # Soft orange
    "unknown": "#f0f0f0"       # Fallback
}


def plot_numeric_box_violin(
        data_dict: dict[str, np.ndarray],
        title: str = "Feature Distribution Across Dataset",
        ylabel: str = "Values",
        highlight_points: Optional[dict[str, float]] = None,
        save_path: Optional[str] = None
    )-> None:
    """Generates box or violin plots for multiple features across the dataset."""
    if not data_dict:
        return

    labels = list(data_dict.keys())
    values = [np.array(v)[~np.isnan(v)] for v in data_dict.values()]  # Filter out NaNs

    if not labels or all(len(v) == 0 for v in values):
        return

    plt.figure(figsize=((max(8, len(labels) * 1.2), 5.5)))

    # Render violin plots for the baseline dataset distribution
    parts = plt.violinplot(values, showmeans=True, showmedians=True)
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B0', '#CCB974']
    
    for pc_idx, pc in enumerate(parts['bodies']):
        c = colors[pc_idx % len(colors)]
        pc.set_facecolor(c)
        pc.set_edgecolor('#1D3557')
        pc.set_alpha(0.6)

    for key in ['cmean', 'cmedians', 'cbars', 'cmins', 'cmaxes']:
        if key in parts:
            parts[key].set_edgecolor('#1d3557')
            parts[key].set_linewidth(1.2)

    if highlight_points:
        for idx, label in enumerate(labels):
            if label in highlight_points:
                val = highlight_points[label]
                if val is not None and not np.isnan(val):
                    plt.plot(
                        idx, val,
                        marker='o', markersize=8,
                        markeredgecolor='black', markeredgewidth=1.2,
                        zorder=5, label = 'Item Value' if idx == 1 else ""
                    )

    plt.xticks(np.arange(1, len(labels) + 1), labels, rotation=15, ha='center', fontsize=9.5)
    plt.title(title, fontsize=12, fontweight='bold', pad=12)
    plt.ylabel(ylabel, fontsize=10)
    plt.grid(axis='y', alpha=0.3, linestyle=':')
    
    if highlight_points and any(v is not None for v in highlight_points.values()):
        plt.legend(loc='upper right', frameon=True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()



def plot_grouped_violin_panels(
    grouped_data: List[Dict[str, Union[Dict[str, np.ndarray], str]]],
    title: str = "Feature Distributions Grouped by Scale",
    highlight_points: Optional[List[Dict[str, float]]] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Plots grouped violin subpanels, optionally highlighting individual item values 
    across each feature group.
    """
    n_groups = len(grouped_data)
    if n_groups == 0:
        return

    # Determine layout grid
    if n_groups <= 2:
        fig, axes = plt.subplots(1, n_groups, figsize=(6 * n_groups, 5.5))
    elif n_groups == 3:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    elif n_groups == 4:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    else:
        rows = (n_groups + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(16, 4.5 * rows))

    axes = np.atleast_1d(axes).flatten()
    colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B0', '#CCB974']

    for g_idx, group in enumerate(grouped_data):
        ax = axes[g_idx]
        features_dict = group["features"]
        labels = list(features_dict.keys())
        values = [np.array(v)[~np.isnan(np.array(v).astype(float))] for v in features_dict.values()]

        if any(len(v) > 0 for v in values):
            parts = ax.violinplot(values, showmeans=True, showmedians=True)
            for pc_idx, pc in enumerate(parts['bodies']):
                c = colors[pc_idx % len(colors)]
                pc.set_facecolor(c)
                pc.set_edgecolor('#1D3557')
                pc.set_alpha(0.7)
            for key in ['cmeans', 'cmedians', 'cbars', 'cmins', 'cmaxes']:
                if key in parts:
                    parts[key].set_edgecolor('#1D3557')
                    parts[key].set_linewidth(1.2)

        if highlight_points:
            for idx, label in enumerate(labels, start=1):
                if label in highlight_points:
                    val = highlight_points[label]
                    if val is not None and not np.isnan(float(val)):
                        ax.plot(
                            idx, val, 
                            marker='o', markersize=8, color='#E63946', 
                            markeredgecolor='black', markeredgewidth=1.2, 
                            zorder=5, label='Item Value' if (g_idx == 0 and idx == 1) else ""
                        )

        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=15, ha='center', fontsize=9.5)
        ax.set_title(group.get("title", ""), fontsize=11, fontweight='bold', pad=10)
        ax.set_ylabel(group.get("ylabel", "Values"), fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle=':')

    # Hide extra empty axes in multi-row grid layouts
    for extra_ax in axes[n_groups:]:
        extra_ax.set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_categorical_histogram(
        categories: np.ndarray,
        title: str = "Eye Direction Distribution",
        xlabel: str = "Direction Category",
        ylabel: str = "Frequency",
        save_path: Optional[str] = None
    ) -> None:
    """Plots a frequency bar/histogram for categorical data (e.g., Eye Directions)."""
    clean_cats = [str(c) for c in categories if c is not None and str(c) != 'nan']
    if not clean_cats:
        return

    unique, counts = np.unique(clean_cats, return_counts=True)
    palette = [EYE_DIR_COLORS.get(str(u).lower(), '#888888') for u in unique]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(unique, counts, color=palette, edgecolor='#2E3440', linewidth=1.2, alpha=0.85)

    # Add count labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + (max(counts) * 0.01),
                f'{yval:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle=':')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_stacked_shaded_timeseries(
    subplots_data: list[dict[str, Union[dict[str, np.ndarray], str]]],
    categorical_series: np.ndarray,
    indices: Optional[np.ndarray] = None,
    title: str = "Stacked Multi-Metric View",
    xlabel: str = "Time (seconds)",
    save_path: Optional[str] = None
) -> None:
    """
    Plots stacked multi-metric time series with background vertical span shading 
    representing categorical state shifts (e.g., Eye Direction).
    """
    n_plots = len(subplots_data)
    if n_plots == 0:
        return

    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    time_axis = indices if indices is not None else np.arange(len(categorical_series))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    line_styles = ['-', '--', '-.', ':']

    # --- Background Shading based on Categorical Series ---
    shading_handles = {}
    if len(categorical_series) > 0:
        # Determine continuous spans of same state
        spans = []
        curr_state = str(categorical_series[0]).lower()
        start_idx = 0

        for i in range(1, len(categorical_series)):
            state = str(categorical_series[i]).lower()
            if state != curr_state:
                spans.append((start_idx, i - 1, curr_state))
                curr_state = state
                start_idx = i
        spans.append((start_idx, len(categorical_series) - 1, curr_state))

        # Shade each subplot
        for ax in axes:
            for s_idx, e_idx, state in spans:
                t_start = time_axis[s_idx]
                t_end = time_axis[min(e_idx + 1, len(time_axis) - 1)]
                bg_color = EYE_DIR_COLORS.get(state, EYE_DIR_COLORS["unknown"])
                
                ax.axvspan(t_start, t_end, color=bg_color, alpha=0.30, zorder=0)
                if state not in shading_handles and state in EYE_DIR_COLORS:
                    shading_handles[state] = mpatches.Patch(color=bg_color, alpha=0.4, label=f"Gaze: {state.title()}")

    # --- Line Plotting per Subplot ---
    for ax_idx, config in enumerate(subplots_data):
        ax = axes[ax_idx]
        data_dict = config["data"]
        ylabel = config.get("ylabel", "Values")
        sub_title = config.get("title", "")

        for idx, (label, values) in enumerate(data_dict.items()):
            color = colors[idx % len(colors)]
            style = line_styles[idx % len(line_styles)]
            ax.plot(time_axis, values, color=color, linestyle=style, linewidth=2, alpha=0.9, label=label, zorder=3)

        ax.set_title(sub_title, fontsize=11, fontweight='bold', loc='left')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="both", alpha=0.3, linestyle=":", zorder=1)

        # Merge line legend and background shading legend
        line_handles, line_labels = ax.get_legend_handles_labels()
        all_handles = line_handles + list(shading_handles.values())
        ax.legend(handles=all_handles, loc='upper right', framealpha=0.9, fontsize=8.5)

    axes[-1].set_xlabel(xlabel, fontsize=11)
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_correlation_matrix(
    data_matrix: np.ndarray,
    feature_names: list[str],
    title: str = "Feature Correlation Matrix",
    save_path: Optional[str] = None
) -> None:
    """Computes and plots Pearson correlation matrix heatmap for numeric features."""
    if data_matrix.size == 0 or len(feature_names) == 0:
        return

    # Convert to numeric float array and drop rows containing NaN
    valid_mask = ~np.isnan(data_matrix.astype(float)).any(axis=1)
    clean_data = data_matrix[valid_mask].astype(float)

    if clean_data.shape[0] < 2:
        return

    corr = np.corrcoef(clean_data, rowvar=False)

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                xticklabels=feature_names, yticklabels=feature_names,
                cbar_kws={'label': 'Correlation Coefficient'})
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.title(title, fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def compute_matrix_stats(values: np.ndarray, feature_names: list[str]) -> dict:
    """Computes basic statistics (min, max, mean, median, standard deviation) for a given list of numerical values."""
    if values is None:
        return {"mean": None, "median": None, "std_dev": None}

    min_value = np.nanmin(values, axis=0)
    max_value = np.nanmax(values, axis=0)
    mean_value = np.nanmean(values, axis=0)
    median_value = np.nanmedian(values, axis=0)
    std_dev_value = np.nanstd(values, axis=0)

    summary = {}
    for i, name in enumerate(feature_names):
        summary[name] = {
            "min": min_value[i],
            "max": max_value[i],
            "mean": mean_value[i],
            "median": median_value[i],
            "std_dev": std_dev_value[i]
        }
    return summary


def plot_grouped(
        data_dict: dict[str, np.ndarray], 
        indices: Optional[np.ndarray] = None,
        plot_type: str = "histogram", 
        title: str = "Histogram", 
        xlabel: str = "Values", 
        ylabel: str = "Frequency", 
        bins: int = 10, 
        save_path: Optional[str] = None
    )-> None:
    """Plots multiple groups of data either as histograms or time series on the same graph, based on the provided data dictionary."""
    if not data_dict: return None
    
    plt.figure(figsize=(11, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    line_styles = ['-', '--', '-.', ':']

    for idx, (label, values) in enumerate(data_dict.items()):
        color = colors[idx % len(colors)]
        line_style = line_styles[idx % len(line_styles)]
        
        if plot_type == "histogram":
            plt.hist(values, bins=bins, color=color, alpha=0.35, label=label, edgecolor=color, linewidth=1.5)
            plt.hist(values, bins=bins, color=color, histtype='step', linewidth=2)
        elif plot_type == "timeseries":
            time_axis = indices if indices is not None else np.arange(len(values))
            plt.plot(time_axis, values, label=label, color=color, linestyle=line_style, linewidth=2, alpha=0.85)
        else:
            print(f"Unsupported plot type: {plot_type}. Supported types are 'histogram' and 'timeseries'.")
            return None
    
    plt.title(title, fontsize=13, fontweight='bold')
    plt.xlabel(xlabel, fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    plt.grid(axis="both" if plot_type == "timeseries" else "y", alpha=0.4, linestyle=':')
    plt.legend(loc='upper right', frame_alpha=0.9)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_stacked(
    subplots_data: list[dict[str, Union[dict[str, np.ndarray], str]]],
    indices: Optional[np.ndarray] = None,
    plot_type: str = "timeseries",
    title: str = "Stacked Multi-Metric View",
    xlabel: str = "Time (seconds)",
    bins: int = 15,
    save_path: Optional[str] = None
) -> None:
    """Plots multiple grouped graphs stacked vertically sharing the X-axis."""
    n_plots = len(subplots_data)
    if n_plots == 0:
        return

    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots), sharex=(plot_type == "timeseries"))
    if n_plots == 1:
        axes = [axes]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    line_styles = ['-', '--', '-.', ':']

    for ax_idx, config in enumerate(subplots_data):
        ax = axes[ax_idx]
        data_dict = config["data"]
        ylabel = config.get("ylabel", "Values")
        sub_title = config.get("title", "")

        for idx, (label, values) in enumerate(data_dict.items()):
            color = colors[idx % len(colors)]
            style = line_styles[idx % len(line_styles)]

            if plot_type == "histogram":
                ax.hist(values, bins=bins, color=color, alpha=0.35, label=label, edgecolor=color, linewidth=1.5)
                ax.hist(values, bins=bins, color=color, histtype='step', linewidth=2)
            elif plot_type == "timeseries":
                time_axis = indices if indices is not None else np.arange(len(values))
                ax.plot(time_axis, values, color=color, linestyle=style, linewidth=2, alpha=0.85, label=label)

        ax.set_title(sub_title, fontsize=11, fontweight='bold', loc='left')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="both" if plot_type == "timeseries" else "y", alpha=0.4, linestyle=":")
        ax.legend(loc='upper right', framealpha=0.9, fontsize=9)

    axes[-1].set_xlabel(xlabel, fontsize=11)
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


class DatasetSummaryReporter:
    """Handles high-level synthesis across all dataset samples."""
    
    @staticmethod
    def generate_global_boxplot(data_dict: dict[str, np.ndarray], title: str, save_path: str):
        """Generates a single boxplot comparing features across the ENTIRE dataset."""
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=pd.DataFrame(data_dict), orient='v', palette='Set2')
        plt.title(title)
        plt.ylabel("Value Range")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    @staticmethod
    def write_markdown_summary(stats_df: pd.DataFrame, report_path: str, title: str):
        """Outputs an executive summary in Markdown format."""
        with open(report_path, "w") as f:
            f.write(f"# Dataset Summary Report: {title}\n\n")
            f.write("## Descriptive Statistics\n\n")
            f.write(stats_df.to_markdown())
            f.write("\n\n## Global Distribution Plots\n\n")
            f.write("![Global Distribution](global_boxplot.png)\n")