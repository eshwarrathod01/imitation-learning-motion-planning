"""
Data transforms for image, LiDAR, and state preprocessing.
"""

import torch
import torchvision.transforms as T
import numpy as np
from typing import Optional, Tuple, List
import random


class ImageTransform:
    """Compose image transformations for driving data."""
    
    def __init__(
        self,
        resize: Tuple[int, int] = (224, 224),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        augment: bool = False
    ):
        """
        Initialize image transform.
        
        Args:
            resize: Target image size (H, W)
            mean: Normalization mean (ImageNet default)
            std: Normalization std (ImageNet default)
            augment: Whether to apply data augmentation
        """
        transforms = []
        
        if augment:
            transforms.extend([
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                T.RandomGrayscale(p=0.05),
            ])
        
        transforms.extend([
            T.Resize(resize),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])
        
        self.transform = T.Compose(transforms)
    
    def __call__(self, image):
        """Apply transform to image."""
        return self.transform(image)


class LiDARTransform:
    """Transform LiDAR point cloud data."""
    
    def __init__(
        self,
        max_points: int = 50000,
        voxel_size: Optional[float] = None,
        range_filter: Optional[Tuple[float, float, float, float, float, float]] = None,
        normalize: bool = True,
        augment: bool = False
    ):
        """
        Initialize LiDAR transform.
        
        Args:
            max_points: Maximum number of points to keep
            voxel_size: Voxel size for downsampling (None to disable)
            range_filter: [x_min, x_max, y_min, y_max, z_min, z_max]
            normalize: Whether to normalize point coordinates
            augment: Whether to apply data augmentation
        """
        self.max_points = max_points
        self.voxel_size = voxel_size
        self.range_filter = range_filter
        self.normalize = normalize
        self.augment = augment
    
    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        """
        Apply transform to point cloud.
        
        Args:
            points: Point cloud tensor (N, 3 or 4) where columns are [x, y, z, intensity]
            
        Returns:
            Transformed point cloud
        """
        if not isinstance(points, torch.Tensor):
            points = torch.from_numpy(np.array(points)).float()
        
        # Range filtering
        if self.range_filter is not None:
            x_min, x_max, y_min, y_max, z_min, z_max = self.range_filter
            mask = (
                (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
                (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
                (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
            )
            points = points[mask]
        
        # Data augmentation
        if self.augment:
            # Random rotation around z-axis
            angle = random.uniform(-np.pi/18, np.pi/18)  # ±10 degrees
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot_matrix = torch.tensor([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0],
                [0, 0, 1]
            ], dtype=points.dtype)
            points[:, :3] = points[:, :3] @ rot_matrix.T
            
            # Random translation
            translation = torch.randn(3) * 0.1  # Small random shift
            points[:, :3] += translation
        
        # Voxel downsampling (simple implementation)
        if self.voxel_size is not None:
            points = self._voxel_downsample(points, self.voxel_size)
        
        # Limit number of points
        if len(points) > self.max_points:
            indices = torch.randperm(len(points))[:self.max_points]
            points = points[indices]
        elif len(points) < self.max_points:
            # Pad with zeros
            padding = torch.zeros(self.max_points - len(points), points.shape[1])
            points = torch.cat([points, padding], dim=0)
        
        # Normalize
        if self.normalize:
            # Normalize xyz coordinates
            xyz_mean = points[:, :3].mean(dim=0)
            xyz_std = points[:, :3].std(dim=0) + 1e-8
            points[:, :3] = (points[:, :3] - xyz_mean) / xyz_std
        
        return points
    
    @staticmethod
    def _voxel_downsample(points: torch.Tensor, voxel_size: float) -> torch.Tensor:
        """
        Downsample point cloud using voxel grid.
        
        Args:
            points: Input points (N, C)
            voxel_size: Size of voxel
            
        Returns:
            Downsampled points
        """
        # Compute voxel indices
        voxel_indices = (points[:, :3] / voxel_size).floor().long()
        
        # Get unique voxels
        unique_voxels, inverse_indices = torch.unique(voxel_indices, dim=0, return_inverse=True)
        
        # Average points in each voxel
        downsampled = []
        for i in range(len(unique_voxels)):
            mask = inverse_indices == i
            voxel_points = points[mask]
            centroid = voxel_points.mean(dim=0)
            downsampled.append(centroid)
        
        return torch.stack(downsampled)


class LiDARToBEV:
    """Convert LiDAR point cloud to Bird's Eye View representation."""
    
    def __init__(
        self,
        x_range: Tuple[float, float] = (-50, 50),
        y_range: Tuple[float, float] = (-50, 50),
        z_range: Tuple[float, float] = (-3, 3),
        resolution: float = 0.2,
        features: List[str] = ['occupancy', 'height', 'intensity']
    ):
        """
        Initialize BEV transform.
        
        Args:
            x_range: Range in x direction (meters)
            y_range: Range in y direction (meters)
            z_range: Range in z direction (meters)
            resolution: Grid resolution (meters per pixel)
            features: Features to encode in BEV
        """
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range
        self.resolution = resolution
        self.features = features
        
        self.x_size = int((x_range[1] - x_range[0]) / resolution)
        self.y_size = int((y_range[1] - y_range[0]) / resolution)
    
    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        """
        Convert point cloud to BEV image.
        
        Args:
            points: Point cloud (N, 3 or 4) [x, y, z, intensity]
            
        Returns:
            BEV image tensor (C, H, W)
        """
        if not isinstance(points, torch.Tensor):
            points = torch.from_numpy(np.array(points)).float()
        
        # Filter points in range
        mask = (
            (points[:, 0] >= self.x_range[0]) & (points[:, 0] < self.x_range[1]) &
            (points[:, 1] >= self.y_range[0]) & (points[:, 1] < self.y_range[1]) &
            (points[:, 2] >= self.z_range[0]) & (points[:, 2] < self.z_range[1])
        )
        points = points[mask]
        
        # Convert to pixel coordinates
        pixel_x = ((points[:, 0] - self.x_range[0]) / self.resolution).long()
        pixel_y = ((points[:, 1] - self.y_range[0]) / self.resolution).long()
        
        # Create BEV image
        num_features = len(self.features)
        bev = torch.zeros(num_features, self.x_size, self.y_size)
        
        for i, feature in enumerate(self.features):
            if feature == 'occupancy':
                # Binary occupancy
                bev[i, pixel_x, pixel_y] = 1.0
            elif feature == 'height':
                # Max height in each pixel
                heights = points[:, 2]
                for px, py, h in zip(pixel_x, pixel_y, heights):
                    bev[i, px, py] = max(bev[i, px, py], h)
            elif feature == 'intensity':
                # Average intensity
                if points.shape[1] > 3:
                    intensities = points[:, 3]
                    for px, py, intensity in zip(pixel_x, pixel_y, intensities):
                        bev[i, px, py] += intensity
                    # Normalize by occupancy
                    bev[i] = torch.where(bev[0] > 0, bev[i] / bev[0], bev[i])
        
        return bev


class StateTransform:
    """Transform vehicle state vector."""
    
    def __init__(
        self,
        normalize: bool = True,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None
    ):
        """
        Initialize state transform.
        
        Args:
            normalize: Whether to normalize state
            mean: Mean for normalization
            std: Std for normalization
        """
        self.normalize = normalize
        self.mean = mean
        self.std = std
    
    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        """
        Apply transform to state vector.
        
        Args:
            state: State vector
            
        Returns:
            Transformed state
        """
        if not isinstance(state, torch.Tensor):
            state = torch.from_numpy(np.array(state)).float()
        
        if self.normalize and self.mean is not None and self.std is not None:
            mean = torch.from_numpy(self.mean).float()
            std = torch.from_numpy(self.std).float()
            state = (state - mean) / (std + 1e-8)
        
        return state


class ActionNoise:
    """Add noise to actions for robustness."""
    
    def __init__(self, noise_scale: float = 0.01):
        """
        Initialize action noise.
        
        Args:
            noise_scale: Standard deviation of Gaussian noise
        """
        self.noise_scale = noise_scale
    
    def __call__(self, action: torch.Tensor) -> torch.Tensor:
        """Add noise to action."""
        noise = torch.randn_like(action) * self.noise_scale
        return action + noise
