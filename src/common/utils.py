"""
Utility functions for imitation learning system.
"""

import os
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import json
import pickle
from datetime import datetime


def set_random_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make PyTorch deterministic (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(cuda: bool = True) -> torch.device:
    """
    Get the appropriate device for PyTorch operations.
    
    Args:
        cuda: Whether to use CUDA if available
        
    Returns:
        torch.device object
    """
    if cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU device")
    
    return device


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: str,
    filename: str = "checkpoint.pth",
    is_best: bool = False
) -> None:
    """
    Save model checkpoint.
    
    Args:
        state: Dictionary containing model state, optimizer state, etc.
        checkpoint_dir: Directory to save checkpoint
        filename: Checkpoint filename
        is_best: Whether this is the best model so far
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = checkpoint_dir / filename
    torch.save(state, filepath)
    
    if is_best:
        best_filepath = checkpoint_dir / "best_model.pth"
        torch.save(state, best_filepath)


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into (optional)
        device: Device to map tensors to
        
    Returns:
        Dictionary containing checkpoint data
    """
    if device is None:
        device = torch.device("cpu")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Save dictionary to JSON file.
    
    Args:
        data: Dictionary to save
        filepath: Path to JSON file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> Dict[str, Any]:
    """
    Load dictionary from JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Dictionary loaded from JSON
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: str) -> None:
    """
    Save data to pickle file.
    
    Args:
        data: Data to save
        filepath: Path to pickle file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: str) -> Any:
    """
    Load data from pickle file.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Loaded data
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def ensure_dir(directory: str) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        directory: Directory path
        
    Returns:
        Path object
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_timestamp() -> str:
    """
    Get current timestamp as string.
    
    Returns:
        Timestamp string in format YYYYMMDD_HHMMSS
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def moving_average(data: List[float], window_size: int = 10) -> List[float]:
    """
    Compute moving average of data.
    
    Args:
        data: List of values
        window_size: Size of moving window
        
    Returns:
        List of moving averages
    """
    if len(data) < window_size:
        return data
    
    result = []
    for i in range(len(data)):
        start = max(0, i - window_size + 1)
        window = data[start:i+1]
        result.append(sum(window) / len(window))
    
    return result


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-pi, pi] range.
    
    Args:
        angle: Angle in radians
        
    Returns:
        Normalized angle
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def compute_rotation_matrix(yaw: float) -> np.ndarray:
    """
    Compute 2D rotation matrix from yaw angle.
    
    Args:
        yaw: Yaw angle in radians
        
    Returns:
        2x2 rotation matrix
    """
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    return np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw, cos_yaw]
    ])


def transform_points(points: np.ndarray, translation: np.ndarray, rotation: float) -> np.ndarray:
    """
    Transform 2D points by translation and rotation.
    
    Args:
        points: Nx2 array of points
        translation: 2D translation vector
        rotation: Rotation angle in radians
        
    Returns:
        Transformed Nx2 array of points
    """
    rot_matrix = compute_rotation_matrix(rotation)
    return (rot_matrix @ points.T).T + translation


def compute_path_length(waypoints: np.ndarray) -> float:
    """
    Compute total length of a path defined by waypoints.
    
    Args:
        waypoints: Nx2 array of waypoints
        
    Returns:
        Total path length
    """
    if len(waypoints) < 2:
        return 0.0
    
    diffs = np.diff(waypoints, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    return np.sum(distances)


def interpolate_waypoints(
    waypoints: np.ndarray,
    num_points: int
) -> np.ndarray:
    """
    Interpolate waypoints to get more points along the path.
    
    Args:
        waypoints: Nx2 array of waypoints
        num_points: Number of interpolated points
        
    Returns:
        Interpolated waypoints
    """
    if len(waypoints) < 2:
        return waypoints
    
    # Compute cumulative distances
    diffs = np.diff(waypoints, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    cumulative_distances = np.concatenate([[0], np.cumsum(distances)])
    
    # Interpolate
    total_distance = cumulative_distances[-1]
    new_distances = np.linspace(0, total_distance, num_points)
    
    interpolated = np.zeros((num_points, 2))
    for i, dist in enumerate(new_distances):
        idx = np.searchsorted(cumulative_distances, dist)
        if idx == 0:
            interpolated[i] = waypoints[0]
        elif idx >= len(waypoints):
            interpolated[i] = waypoints[-1]
        else:
            # Linear interpolation between waypoints[idx-1] and waypoints[idx]
            t = (dist - cumulative_distances[idx-1]) / distances[idx-1]
            interpolated[i] = (1 - t) * waypoints[idx-1] + t * waypoints[idx]
    
    return interpolated
