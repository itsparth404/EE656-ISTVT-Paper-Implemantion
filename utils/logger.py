"""
utils/logger.py — Dual-sink logger: writes to train.log and console simultaneously.
"""

import logging
import sys
from pathlib import Path


def get_logger(name: str = "istvt", log_dir: str = "logs") -> logging.Logger:
    """
    Return a named logger that writes to both a log file and stdout.

    Idempotent — calling twice with the same name returns the same logger
    without duplicating handlers.

    Parameters
    ----------
    name    : str   Logger name.       Default "istvt".
    log_dir : str   Directory for the log file.  Default "logs/".

    Returns
    -------
    logging.Logger
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / "train.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers when get_logger is called more than once
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s  [%(levelname)-8s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — appends to train.log
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler — writes to stdout
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger
