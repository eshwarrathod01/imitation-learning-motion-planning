"""
Seeding utilities for reproducible experiments.
"""

import os
import random
import numpy as np
import torch
from typing import Optional


def set_seed(seed: int) -> None:
    """
    Set random seed for all libraries to ensure reproducibility.
    
    Args:
        seed: Random seed value
    """
    # Python random
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make PyTorch deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variable for hash randomization
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_random_state() -> dict:
    """
    Get current random state from all libraries.
    
    Returns:
        Dictionary containing random states
    """
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    }


def set_random_state(state: dict) -> None:
    """
    Restore random state from saved state.
    
    Args:
        state: Dictionary containing random states
    """
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['torch_cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state['torch_cuda'])


class SeedContext:
    """Context manager for temporary seed setting."""
    
    def __init__(self, seed: int):
        """
        Initialize seed context.
        
        Args:
            seed: Temporary seed value
        """
        self.seed = seed
        self.saved_state = None
    
    def __enter__(self):
        """Save current state and set new seed."""
        self.saved_state = get_random_state()
        set_seed(self.seed)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore previous random state."""
        if self.saved_state is not None:
            set_random_state(self.saved_state)


def worker_init_fn(worker_id: int, base_seed: Optional[int] = None) -> None:
    """
    Worker initialization function for DataLoader to ensure different seeds per worker.
    
    Args:
        worker_id: DataLoader worker ID
        base_seed: Base seed (optional)
    """
    if base_seed is None:
        base_seed = torch.initial_seed() % (2**32)
    
    seed = base_seed + worker_id
    np.random.seed(seed)
    random.seed(seed)
