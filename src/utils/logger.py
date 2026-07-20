# ================================================================
# src/utils/logger.py — Logging Utility
# ================================================================
# What is logging?
#   Instead of using print() everywhere, logging gives you:
#     - Timestamps on every message
#     - Log levels (INFO, WARNING, ERROR)
#     - Simultaneous output to terminal AND a log file
#     - Easy to disable debug messages in production
#
# Why not just use print()?
#   print() only shows on screen and disappears when terminal closes.
#   Logging saves everything to a file — you can review training
#   history even after the run finishes.
# ================================================================

import logging   # Python's built-in logging module
import os        # for creating log directories
from datetime import datetime  # for timestamped log filenames


def get_logger(name: str, log_dir: str = "results") -> logging.Logger:
    """
    Creates and returns a logger that writes to both:
      1. Terminal (so you see output in real time)
      2. A log file (so you have a permanent record)

    Args:
        name:    name for this logger — usually the model name
                 e.g. "DeiT-Small" or "ResNet-50"
        log_dir: folder where the log file is saved

    Returns:
        logger: a configured Python logger object

    Usage:
        logger = get_logger("DeiT-Small")
        logger.info("Training started")
        logger.warning("Low GPU memory")
        logger.error("File not found")
    """

    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Generate timestamped filename so each run has its own log
    # e.g. "results/DeiT-Small_20260621_153045.log"
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file   = os.path.join(log_dir, f"{name}_{timestamp}.log")

    # Create a logger with the given name
    # logging.getLogger() returns the same logger if called twice with same name
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    # DEBUG level = show all messages (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    # Prevent duplicate handlers if logger already configured
    # This happens when get_logger() is called multiple times
    if logger.handlers:
        logger.handlers.clear()

    # ── Format ──────────────────────────────────────────────────
    # Define how each log message looks
    # %(asctime)s    = timestamp e.g. "2026-06-21 15:30:45"
    # %(name)s       = logger name e.g. "DeiT-Small"
    # %(levelname)s  = log level e.g. "INFO"
    # %(message)s    = the actual message
    formatter = logging.Formatter(
        fmt   ="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── Handler 1: Terminal output ───────────────────────────────
    # StreamHandler sends log messages to the terminal (stdout)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    # INFO level = show INFO, WARNING, ERROR (skip DEBUG messages)
    console_handler.setFormatter(formatter)

    # ── Handler 2: File output ───────────────────────────────────
    # FileHandler writes log messages to a .log file on disk
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    # DEBUG level = save everything including debug messages
    file_handler.setFormatter(formatter)

    # Add both handlers to the logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info(f"Logger initialized — log file: {log_file}")
    return logger
