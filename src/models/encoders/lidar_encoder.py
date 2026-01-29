"""
LiDAR encoder for 3D point cloud processing.
Implements PointNet-style architecture and BEV CNN encoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class PointNetEncoder(nn.Module):
    """PointNet-based encoder for point cloud data."""
    
    def __init__(
        self,
        input_channels: int = 4,
        output_dim: int = 256,
        use_batch_norm: bool = True
    ):
        """
        Initialize PointNet encoder.
        
        Args:
            input_channels: Number of input channels per point (x, y, z, intensity)
            output_dim: Output feature dimension
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.output_dim = output_dim
        
        # Shared MLPs for point-wise features
        self.conv1 = nn.Conv1d(input_channels, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        
        if use_batch_norm:
            self.bn1 = nn.BatchNorm1d(64)
            self.bn2 = nn.BatchNorm1d(128)
            self.bn3 = nn.BatchNorm1d(256)
        else:
            self.bn1 = nn.Identity()
            self.bn2 = nn.Identity()
            self.bn3 = nn.Identity()
        
        # Global feature projection
        self.projection = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through PointNet encoder.
        
        Args:
            x: Input point cloud (B, N, C) where N is number of points, C is channels
            
        Returns:
            Encoded features (B, output_dim)
        """
        # Transpose to (B, C, N) for conv1d
        x = x.transpose(1, 2)
        
        # Point-wise feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Global max pooling
        x = torch.max(x, dim=2)[0]
        
        # Project to output dimension
        x = self.projection(x)
        
        return x


class BEVEncoder(nn.Module):
    """CNN encoder for Bird's Eye View representation of LiDAR."""
    
    def __init__(
        self,
        input_channels: int = 3,
        output_dim: int = 256
    ):
        """
        Initialize BEV encoder.
        
        Args:
            input_channels: Number of BEV channels (e.g., occupancy, height, intensity)
            output_dim: Output feature dimension
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.output_dim = output_dim
        
        # CNN layers for BEV processing
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Projection
        self.projection = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through BEV encoder.
        
        Args:
            x: BEV image (B, C, H, W)
            
        Returns:
            Encoded features (B, output_dim)
        """
        # Convolutional features
        x = self.conv_layers(x)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # Projection
        x = self.projection(x)
        
        return x


class HybridLiDAREncoder(nn.Module):
    """Hybrid encoder combining PointNet and BEV representations."""
    
    def __init__(
        self,
        pointnet_config: dict,
        bev_config: dict,
        output_dim: int = 256
    ):
        """
        Initialize hybrid LiDAR encoder.
        
        Args:
            pointnet_config: Configuration for PointNet branch
            bev_config: Configuration for BEV branch
            output_dim: Output feature dimension
        """
        super().__init__()
        
        self.pointnet = PointNetEncoder(**pointnet_config)
        self.bev = BEVEncoder(**bev_config)
        
        # Fusion layer
        combined_dim = pointnet_config['output_dim'] + bev_config['output_dim']
        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, points: torch.Tensor, bev: torch.Tensor) -> torch.Tensor:
        """
        Forward pass combining point cloud and BEV.
        
        Args:
            points: Point cloud (B, N, C)
            bev: BEV image (B, C, H, W)
            
        Returns:
            Fused features (B, output_dim)
        """
        pointnet_features = self.pointnet(points)
        bev_features = self.bev(bev)
        
        # Concatenate and fuse
        combined = torch.cat([pointnet_features, bev_features], dim=1)
        fused = self.fusion(combined)
        
        return fused


def build_lidar_encoder(config: dict) -> nn.Module:
    """
    Build LiDAR encoder from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        LiDAR encoder module
    """
    encoder_type = config.get('type', 'pointnet')
    
    if encoder_type == 'pointnet':
        return PointNetEncoder(
            input_channels=config.get('input_channels', 4),
            output_dim=config.get('output_dim', 256),
            use_batch_norm=config.get('use_batch_norm', True)
        )
    elif encoder_type == 'bev':
        return BEVEncoder(
            input_channels=config.get('bev_channels', 3),
            output_dim=config.get('output_dim', 256)
        )
    elif encoder_type == 'hybrid':
        return HybridLiDAREncoder(
            pointnet_config=config.get('pointnet_config'),
            bev_config=config.get('bev_config'),
            output_dim=config.get('output_dim', 256)
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
