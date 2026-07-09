"""
utils/seed.py — Global seed setter for reproducible experiments.

Sets seeds for Python's random, NumPy, PyTorch (CPU + CUDA), and disables
CuDNN non-determinism so the same seed produces the same result every run.
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds for reproducibility.

    Parameters
    ----------
    seed : int   Random seed.  Default 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
