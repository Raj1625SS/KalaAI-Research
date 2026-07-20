# ================================================================
# src/utils/seed.py — Reproducibility Utility
# ================================================================
# What is a random seed?
#   Deep learning uses randomness in many places:
#     - Weight initialization (starting values for model parameters)
#     - Data augmentation (random flips, rotations)
#     - Batch shuffling (order images are shown during training)
#
#   Without fixing the seed, you get different results every run.
#   With a fixed seed, results are identical every time.
#
# Why does this matter for research?
#   - Other researchers can reproduce your exact results
#   - You can confirm your own results are consistent
#   - Required by most research paper reviewers
# ================================================================

import random    # Python's built-in random number generator
import numpy     # NumPy's random number generator
import torch     # PyTorch's random number generator


def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds for full reproducibility.

    Args:
        seed: integer value for the seed (default 42 — conventional choice)

    Call this ONCE at the very start of your script,
    before any model or data loading happens.
    """

    # Fix Python's built-in random module
    # Used by: random.shuffle(), random.choice(), etc.
    random.seed(seed)

    # Fix NumPy's random module
    # Used by: data augmentation, array operations
    numpy.random.seed(seed)

    # Fix PyTorch's random module (CPU operations)
    # Used by: weight initialization, dropout
    torch.manual_seed(seed)

    # Fix PyTorch's random module for GPU operations
    # Why separate? GPU has its own random number generator
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU setups

    # Make CUDA operations deterministic
    # Why? Some CUDA operations are non-deterministic by default
    # (they choose fastest algorithm which may vary between runs)
    # Setting this forces deterministic algorithms
    # Trade-off: slightly slower training, but perfectly reproducible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    # benchmark=False: don't auto-tune CUDA kernels (changes between runs)
    # benchmark=True would be faster but non-reproducible
