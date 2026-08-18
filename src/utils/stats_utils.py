import numpy as np

def compute_stats(values) -> dict:
    """
    Computes basic statistics (min, max, mean, median, standard deviation) for a given list of numerical values.

    Args:
        values (list): A list of numerical values. 
    Returns:
        dict: A dictionary containing the mean, median, and standard deviation of the input values.
    """
    if not values:
        return {"mean": None, "median": None, "std_dev": None}

    min_value = np.min(values)
    max_value = np.max(values)
    mean_value = np.mean(values)
    median_value = np.median(values)
    std_dev_value = np.std(values)

    return {
        "min": min_value,
        "max": max_value,
        "mean": mean_value,
        "median": median_value,
        "std_dev": std_dev_value
    }


def summarize_list(list: list[dict]) -> dict:
    """
    Summarizes a list of numerical values by computing basic statistics.

    Args:
        list (list): A list of numerical values.

    Returns:
        dict: A dictionary containing the mean, median, and standard deviation of the input list.
    """
    if not list:
        return {"mean": None, "median": None, "std_dev": None}

    columns = list[0].keys()
    summary = {}
    for column in columns:
        if type(list[0][column]) == str:
            continue  
        values = [item[column] for item in list if item[column] is not None]
        summary[column] = compute_stats(values) if values else {"min": None, "max": None, "mean": None, "median": None, "std_dev": None}
    return summary


def plot_histogram(values, title="Histogram", xlabel="Values", ylabel="Frequency", bins=10, save_path=None, show_histogram=False):
    """
    Plots a histogram for the given list of numerical values.

    Args:
        values (list): A list of numerical values.
        title (str): The title of the histogram.
        xlabel (str): The label for the x-axis.
        ylabel (str): The label for the y-axis.
        bins (int): The number of bins for the histogram.
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.hist(values, bins=bins, color='blue', alpha=0.7)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis='y', alpha=0.75)
    if show_histogram:
        plt.show()

    if save_path:
        plt.savefig(save_path)
