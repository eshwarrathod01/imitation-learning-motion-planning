"""
Multi-modal dataset for imitation learning with multiple sensor inputs.
"""

import torch
from torch.utils.data import Dataset, ConcatDataset
from pathlib import Path
from typing import Dict, List, Optional, Callable
import numpy as np


class MultiModalDataset(Dataset):
    """
    Multi-modal dataset that combines RGB images, LiDAR, and state vectors.
    """
    
    def __init__(
        self,
        base_dataset: Dataset,
        image_transform: Optional[Callable] = None,
        lidar_transform: Optional[Callable] = None,
        state_transform: Optional[Callable] = None,
        action_transform: Optional[Callable] = None,
        normalize_actions: bool = True,
        action_stats: Optional[Dict[str, np.ndarray]] = None
    ):
        """
        Initialize multi-modal dataset.
        
        Args:
            base_dataset: Base dataset providing raw data
            image_transform: Transform for image preprocessing
            lidar_transform: Transform for LiDAR preprocessing
            state_transform: Transform for state preprocessing
            action_transform: Transform for action preprocessing
            normalize_actions: Whether to normalize actions
            action_stats: Action statistics for normalization
        """
        self.base_dataset = base_dataset
        self.image_transform = image_transform
        self.lidar_transform = lidar_transform
        self.state_transform = state_transform
        self.action_transform = action_transform
        self.normalize_actions = normalize_actions
        self.action_stats = action_stats
        
        if self.normalize_actions and self.action_stats is None:
            # Compute statistics from base dataset if not provided
            self.action_stats = self._compute_action_stats()
    
    def _compute_action_stats(self) -> Dict[str, np.ndarray]:
        """Compute action statistics for normalization."""
        if hasattr(self.base_dataset, 'get_statistics'):
            stats = self.base_dataset.get_statistics()
            return {
                'mean': stats['action_mean'],
                'std': stats['action_std']
            }
        else:
            # Compute from scratch
            actions = []
            for i in range(len(self.base_dataset)):
                sample = self.base_dataset[i]
                actions.append(sample['action'].numpy())
            
            actions = np.array(actions)
            return {
                'mean': np.mean(actions, axis=0),
                'std': np.std(actions, axis=0) + 1e-8
            }
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.base_dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing processed multi-modal observations and actions
        """
        sample = self.base_dataset[idx]
        
        output = {}
        
        # Process image
        if 'image' in sample:
            image = sample['image']
            if self.image_transform is not None:
                image = self.image_transform(image)
            output['image'] = image
        
        # Process LiDAR
        if 'lidar' in sample:
            lidar = sample['lidar']
            if self.lidar_transform is not None:
                lidar = self.lidar_transform(lidar)
            output['lidar'] = lidar
        
        # Process state
        if 'state' in sample:
            state = sample['state']
            if self.state_transform is not None:
                state = self.state_transform(state)
            output['state'] = state
        
        # Process action
        action = sample['action']
        if self.normalize_actions and self.action_stats is not None:
            action = (action - torch.from_numpy(self.action_stats['mean']).float()) / \
                    torch.from_numpy(self.action_stats['std']).float()
        if self.action_transform is not None:
            action = self.action_transform(action)
        output['action'] = action
        
        # Copy metadata
        if 'episode_id' in sample:
            output['episode_id'] = sample['episode_id']
        if 'timestep' in sample:
            output['timestep'] = sample['timestep']
        
        return output
    
    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """
        Denormalize action back to original scale.
        
        Args:
            action: Normalized action tensor
            
        Returns:
            Denormalized action
        """
        if self.normalize_actions and self.action_stats is not None:
            mean = torch.from_numpy(self.action_stats['mean']).float().to(action.device)
            std = torch.from_numpy(self.action_stats['std']).float().to(action.device)
            return action * std + mean
        return action


class DAggerDataset(Dataset):
    """
    Dataset for DAgger that aggregates expert demonstrations and policy rollouts.
    """
    
    def __init__(
        self,
        initial_dataset: Dataset,
        aggregation_strategy: str = "append",
        max_size: Optional[int] = None
    ):
        """
        Initialize DAgger dataset.
        
        Args:
            initial_dataset: Initial expert demonstration dataset
            aggregation_strategy: How to aggregate new data ("append", "replace", "mixture")
            max_size: Maximum dataset size
        """
        self.initial_dataset = initial_dataset
        self.aggregation_strategy = aggregation_strategy
        self.max_size = max_size
        self.aggregated_datasets = [initial_dataset]
        
    def add_dataset(self, new_dataset: Dataset, weight: float = 1.0) -> None:
        """
        Add a new dataset to the aggregated collection.
        
        Args:
            new_dataset: New dataset to add
            weight: Weight for sampling from this dataset (for mixture strategy)
        """
        if self.aggregation_strategy == "replace":
            # Replace old data with new data (keep only most recent)
            self.aggregated_datasets = [new_dataset]
        elif self.aggregation_strategy == "append":
            # Append new data
            self.aggregated_datasets.append(new_dataset)
        elif self.aggregation_strategy == "mixture":
            # Keep all datasets with weights
            self.aggregated_datasets.append(new_dataset)
        
        # Apply max size constraint
        if self.max_size is not None:
            self._enforce_max_size()
    
    def _enforce_max_size(self) -> None:
        """Ensure dataset doesn't exceed max size."""
        total_size = sum(len(ds) for ds in self.aggregated_datasets)
        
        if total_size > self.max_size:
            # Remove oldest datasets until under max size
            while total_size > self.max_size and len(self.aggregated_datasets) > 1:
                removed_dataset = self.aggregated_datasets.pop(0)
                total_size -= len(removed_dataset)
    
    def __len__(self) -> int:
        """Return total dataset size."""
        return sum(len(ds) for ds in self.aggregated_datasets)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the aggregated datasets.
        
        Args:
            idx: Sample index
            
        Returns:
            Sample dictionary
        """
        # Find which dataset this index belongs to
        cumulative_size = 0
        for dataset in self.aggregated_datasets:
            if idx < cumulative_size + len(dataset):
                local_idx = idx - cumulative_size
                return dataset[local_idx]
            cumulative_size += len(dataset)
        
        raise IndexError(f"Index {idx} out of range")
    
    def get_concat_dataset(self) -> ConcatDataset:
        """Get PyTorch ConcatDataset of all aggregated datasets."""
        return ConcatDataset(self.aggregated_datasets)


def create_train_val_split(
    dataset: Dataset,
    val_split: float = 0.15,
    shuffle: bool = True,
    seed: int = 42
) -> tuple:
    """
    Split dataset into training and validation sets.
    
    Args:
        dataset: Dataset to split
        val_split: Fraction of data for validation
        shuffle: Whether to shuffle before splitting
        seed: Random seed for shuffling
        
    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    from torch.utils.data import Subset
    
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)
    
    split_idx = int(dataset_size * (1 - val_split))
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    
    return train_dataset, val_dataset


def collate_multimodal_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for multi-modal batches.
    
    Args:
        batch: List of samples
        
    Returns:
        Batched dictionary
    """
    output = {}
    
    # Get all keys from first sample
    keys = batch[0].keys()
    
    for key in keys:
        if key in ['episode_id', 'timestep']:
            # Keep as list for metadata
            output[key] = [sample[key] for sample in batch]
        else:
            # Stack tensors
            output[key] = torch.stack([sample[key] for sample in batch])
    
    return output
