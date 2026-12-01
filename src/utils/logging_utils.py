"""
Standardized logging utility for CLI and Streamlit workflows.
"""

import logging
import sys
from typing import Optional


def setup_logger(
    name: str = "FeatureAnalysis",
    level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Configures and retrieves a logger instance with console and optional file logging.

    Parameters:
        name : str
            Logger identifier.
        level : int
            Logging level (e.g., logging.INFO, logging.DEBUG).
        log_file : Optional[str]
            Optional file path to route log outputs.

    Returns:
        logging.Logger
            Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    # File Handler
    if log_file:
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    return logger