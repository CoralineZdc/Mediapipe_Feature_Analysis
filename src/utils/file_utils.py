"""
Utility functions for file IO, directory setup, and configuration parsing.
"""

import json
from pathlib import Path
from typing import Any, Dict, Union
import yaml


def get_project_root() -> Path:
    """Returns the absolute path to the root directory of the project."""
    return Path(__file__).resolve().parents[2]


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """
    Ensures that a directory exists, creating it and parent directories if needed.

    Parameters:
        dir_path : Union[str, Path]
            Directory path to create.

    Returns:
        Path
            Resolved Path object.
    """
    path = Path(dir_path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Loads and parses a YAML configuration file.

    Parameters:
        config_path : Union[str, Path]
            Path to the YAML file.

    Returns:
        Dict[str, Any]
            Parsed dictionary of configuration options.
    """
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config if config is not None else {}


def save_json(data: Dict[str, Any], output_path: Union[str, Path], indent: int = 4) -> None:
    """
    Saves a dictionary to a JSON file, creating parent directories if necessary.

    Parameters:
        data : Dict[str, Any]
            Dictionary to serialize.
        output_path : Union[str, Path]
            Destination path for the JSON file.
        indent : int
            Indentation spaces (default 4).
    """
    path = Path(output_path).resolve()
    ensure_dir(path.parent)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)


def load_json(input_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Reads a JSON file into a dictionary.

    Parameters:
        input_path : Union[str, Path]
            Path to the JSON file.

    Returns:
        Dict[str, Any]
            Loaded JSON data.
    """
    path = Path(input_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)