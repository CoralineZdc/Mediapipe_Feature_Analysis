import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

def compute_matrix_stats(values: np.ndarray, feature_names: list[str]) -> dict:
    """Computes basic statistics (min, max, mean, median, standard deviation) for a given list of numerical values."""
    if values is None:
        return {"mean": None, "median": None, "std_dev": None}

    min_value = np.min(values, axis=0)
    max_value = np.max(values, axis=0)
    mean_value = np.mean(values, axis=0)
    median_value = np.median(values, axis=0)
    std_dev_value = np.std(values, axis=0)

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


def summarize_list(list: list[dict]) -> dict:
    """Summarizes a list of numerical values by computing basic statistics."""
    if list is None or len(list) == 0:
        return {"mean": None, "median": None, "std_dev": None}

    columns = list[0].keys()
    summary = {}
    for column in columns:
        if type(list[0][column]) == str:
            continue  
        values = [item[column] for item in list if item[column] is not None]
        summary[column] = compute_matrix_stats(np.array(values), [column]) if values else {"min": None, "max": None, "mean": None, "median": None, "std_dev": None}
    return summary



def plot(
        values: np.ndarray, 
        indices: Optional[list] = None,
        plot_type: str = "histogram", 
        title: str = "Histogram", 
        xlabel: str = "Values", 
        ylabel: str = "Frequency", 
        bins: int = 10, 
        save_path: Optional[str] = None
    )-> None:
    """Plots the desired chart for the given list of numerical values."""
    if values is None or len(values) == 0:
        print("No values provided for plotting.")
        return None
    plt.figure(figsize=(10, 6))
    if plot_type == "histogram":
        plt.hist(values, bins=bins, color='blue', alpha=0.7)
        axis, alpha = "y", 0.75
    elif plot_type == "timeseries":
        if indices is None:
            indices = range(len(values))
        plt.plot(indices, values, color='blue', alpha=0.7)
        plt.legend(loc='upper right')
        axis, alpha = "y", 0.75
    else:
        print(f"Unsupported plot type: {plot_type}. Supported types are 'histogram' and 'timeseries'.")
        return None
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis=axis, alpha=alpha)
    if save_path:
        plt.savefig(save_path)
    plt.close()
