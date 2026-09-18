from pathlib import Path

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

EYE_DIR_LABELS = {0.0: "center", 1.0: "down", 2.0: "up", 3.0: "left", 4.0: "right"}


def _prepare_and_save(fig: plt.Figure, save_path: Optional[Path], dpi: int = 200) -> None:
    """Helper to ensure destination directory exists, save figure, and close memory cleanly."""
    try:
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_grouped_violin_panels(
    grouped_data: List[Dict[str, Union[Dict[str, np.ndarray], str]]],
    title: str = "Feature Distributions Grouped by Scale",
    highlight_points: Optional[Dict[str, float]] = None,
    save_path: Optional[Path] = None
) -> None:
    """Renders side-by-side violin plot panels for feature groups (e.g., mouth_press, lip_aperture)."""
    num_panels = len(grouped_data)
    if num_panels == 0:
        return

    fig, axes = plt.subplots(1, num_panels, figsize=(max(4 * num_panels, 8), 5.5), squeeze=False)
    axes = axes.flatten()

    for i, group in enumerate(grouped_data):
        ax = axes[i]
        features_dict = group.get("features", {})
        labels = list(features_dict.keys())
        values = [np.array(v)[~np.isnan(v)] for v in features_dict.values()]

        if values and any(len(v) > 0 for v in values):
            parts = ax.violinplot(values, showmeans=True, showmedians=True)
            colors = sns.color_palette("muted", len(labels))

            for pc_idx, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors[pc_idx % len(colors)])
                pc.set_edgecolor('#1D3557')
                pc.set_alpha(0.6)

            for key in ['cmean', 'cmedians', 'cbars', 'cmins', 'cmaxes']:
                if key in parts:
                    parts[key].set_edgecolor('#1d3557')

            ax.set_xticks(np.arange(1, len(labels) + 1))
            ax.set_xticklabels(labels, rotation=15, ha='center', fontsize=9)
            ax.set_title(group.get("title", f"Group {i+1}"), fontsize=11, fontweight='bold')
            ax.set_ylabel(group.get("ylabel", "Value"), fontsize=9.5)
            ax.grid(axis='y', alpha=0.3, linestyle=':')
            
        if highlight_points:
            for f_idx, label in enumerate(labels):
                val = highlight_points.get(label)
                if val is not None and not np.isnan(float(val)):
                    ax.plot(f_idx + 1, float(val), marker='o', 
                            markersize=8, color='red', zorder=5)

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    _prepare_and_save(fig, save_path)

def plot_numeric_box_violin(
        data_dict: dict[str, np.ndarray],
        title: str = "Feature Distribution Across Dataset",
        ylabel: str = "Values",
        highlight_points: Optional[dict[str, float]] = None,
        save_path: Optional[Path] = None
    )-> None:
    """Plots global feature distributions with optional pinpoint markers for single items/frames."""
    labels = list(data_dict.keys())
    values = [np.array(v)[~np.isnan(v)] for v in data_dict.values()]

    if not labels or all(len(v) == 0 for v in values):
        return

    plt.figure(figsize=(max(8, len(labels) * 1.2), 5.5))
    parts = plt.violinplot(values, showmeans=True, showmedians=True)
    colors = sns.color_palette("Blues_d", len(labels))

    bodies = list(parts['bodies'])
    for pc_idx, pc in enumerate(bodies):
        pc.set_facecolor(colors[pc_idx % len(colors)])
        pc.set_edgecolor('#1D3557')
        pc.set_alpha(0.6)

    for key in ['cmean', 'cmedians', 'cbars', 'cmins', 'cmaxes']:
        if key in parts:
            parts[key].set_edgecolor('#1d3557')

    if highlight_points:
        for idx, label in enumerate(labels):
            if label in highlight_points and highlight_points[label] is not None:
                val = highlight_points[label]
                if not np.isnan(val):
                    plt.plot(idx + 1, val, marker='o', markersize=9,
                             markerfacecolor='red', markeredgecolor='black', zorder=5)

    plt.xticks(np.arange(1, len(labels) + 1), labels, rotation=20, ha='right', fontsize=9)
    plt.title(title, fontsize=12, fontweight='bold', pad=12)
    plt.ylabel(ylabel, fontsize=10)
    plt.grid(axis='y', alpha=0.3, linestyle=':')
    plt.tight_layout()

    _prepare_and_save(plt.gcf(), save_path)


def plot_categorical_histogram(
        categories: np.ndarray,
        title: str = "Eye Direction Distribution",
        save_path: Optional[Path] = None
    ) -> None:
    """Renders a discrete frequency distribution bar chart for categorical metrics (e.g., Eye Direction)."""
    clean_cats = categories[~np.isnan(categories.astype(float))]
    if clean_cats.size == 0:
        return

    # Map numeric representations back to strings if necessary
    str_cats = [EYE_DIR_LABELS.get(float(val), str(val)) if isinstance(val, (int, float, np.number)) else str(val) for val in clean_cats]
    series = pd.Series(str_cats).value_counts()

    plt.figure(figsize=(7, 4.5))
    bar_colors = [EYE_DIR_COLORS.get(cat, "#a0a0a0") for cat in series.index]
    
    bars = plt.bar(list(series.index), series.to_numpy(), color=bar_colors, edgecolor="#333333", alpha=0.85)
    plt.title(title, fontsize=12, fontweight='bold', pad=12)
    plt.ylabel("Count", fontsize=10)
    plt.grid(axis='y', alpha=0.3, linestyle=':')

    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    _prepare_and_save(plt.gcf(), save_path)


def plot_correlation_matrix(
    data_matrix: np.ndarray,
    feature_names: list[str],
    title: str = "Feature Correlation Matrix",
    save_path: Optional[Path] = None
) -> None:
    """Computes and renders a heatmap matrix of Pearson correlations."""
    if data_matrix.size == 0 or len(feature_names) == 0:
        return

    df = pd.DataFrame(data_matrix, columns=feature_names)
    corr = df.corr(method="pearson")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title(title, fontsize=12, fontweight='bold', pad=12)
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    _prepare_and_save(plt.gcf(), save_path)
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.close()


def plot_stacked_shaded_timeseries(
        subplots_data: List[Dict],
        indices: np.ndarray,
        categorical_series: Optional[np.ndarray] = None,
        title: str = "Time-Series Metrics",
        xlabel: str = "Time (s)",
        save_path: Optional[Path] = None
    ) -> None:
    """Renders vertical stacked subplots over time, with optional categorical background shading."""
    num_plots = len(subplots_data)
    if num_plots == 0:
        return

    fig, axes = plt.subplots(num_plots, 1, figsize=(11, 2.5 * num_plots), sharex=True)
    if num_plots == 1:
        axes = [axes]

    for i, group in enumerate(subplots_data):
        ax = axes[i]
        features = group.get("features", {})
        
        for name, series in features.items():
            ax.plot(indices, series, label=name, lw=1.6, alpha=0.85)

        ax.set_title(group.get("title", f"Panel {i+1}"), fontsize=10, fontweight='bold', loc='left')
        ax.set_ylabel(group.get("ylabel", "Value"), fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

        # Background shading according to eye direction category
        if categorical_series is not None and len(categorical_series) == len(indices):
            for j in range(len(indices) - 1):
                cat_val = categorical_series[j]
                cat_name = EYE_DIR_LABELS.get(cat_val, "unknown")
                color = EYE_DIR_COLORS.get(cat_name, "#ffffff")
                if color != "#ffffff":
                    ax.axvspan(indices[j], indices[j+1], color=color, alpha=0.2, linewidth=0)

    # Categorical Legend additions
    if categorical_series is not None:
        patches = [mpatches.Patch(color=color, label=cat.capitalize(), alpha=0.4)
                   for cat, color in EYE_DIR_COLORS.items() if cat != "unknown"]
        axes[0].legend(handles=patches + list(axes[0].get_legend().get_lines()), loc="upper right", fontsize=8)

    axes[-1].set_xlabel(xlabel, fontsize=10)
    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()

    _prepare_and_save(fig, save_path)
