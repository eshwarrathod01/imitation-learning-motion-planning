"""
Image encoder for visual perception.
Uses ResNet-based architecture for feature extraction from RGB images.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class ImageEncoder(nn.Module):
    """CNN encoder for RGB images."""
    
    def __init__(
        self,
        encoder_type: str = "resnet18",
        pretrained: bool = True,
        freeze_layers: int = 0,
        output_dim: int = 256
    ):
        """
        Initialize image encoder.
        
        Args:
            encoder_type: Type of encoder ('resnet18', 'resnet34', 'resnet50')
            pretrained: Whether to use ImageNet pretrained weights
            freeze_layers: Number of initial layers to freeze
            output_dim: Output feature dimension
        """
        super().__init__()
        
        self.encoder_type = encoder_type
        self.output_dim = output_dim
        
        # Load base model
        if encoder_type == "resnet18":
            self.backbone = models.resnet18(pretrained=pretrained)
            backbone_output_dim = 512
        elif encoder_type == "resnet34":
            self.backbone = models.resnet34(pretrained=pretrained)
            backbone_output_dim = 512
        elif encoder_type == "resnet50":
            self.backbone = models.resnet50(pretrained=pretrained)
            backbone_output_dim = 2048
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        
        # Remove final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Freeze layers if requested
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)
        
        # Projection head to output dimension
        self.projection = nn.Sequential(
            nn.Linear(backbone_output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def _freeze_layers(self, num_layers: int) -> None:
        """
        Freeze first N layers of the backbone.
        
        Args:
            num_layers: Number of layers to freeze
        """
        layers = list(self.backbone.children())
        for layer in layers[:num_layers]:
            for param in layer.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through image encoder.
        
        Args:
            x: Input image tensor (B, C, H, W) or (B, T, C, H, W) for temporal
            
        Returns:
            Encoded features (B, output_dim) or (B, T, output_dim)
        """
        # Handle temporal dimension
        temporal = False
        if x.dim() == 5:
            temporal = True
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
        
        # Extract features
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        
        # Project to output dimension
        features = self.projection(features)
        
        # Restore temporal dimension if needed
        if temporal:
            features = features.view(B, T, -1)
        
        return features


class EfficientImageEncoder(nn.Module):
    """Lightweight image encoder for faster inference."""
    
    def __init__(
        self,
        input_channels: int = 3,
        output_dim: int = 256
    ):
        """
        Initialize efficient image encoder.
        
        Args:
            input_channels: Number of input channels
            output_dim: Output feature dimension
        """
        super().__init__()
        
        self.output_dim = output_dim
        
        # Lightweight CNN architecture
        self.conv_layers = nn.Sequential(
            # Block 1: 224x224 -> 112x112
            nn.Conv2d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Block 2: 112x112 -> 56x56
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Block 3: 56x56 -> 28x28
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Block 4: 28x28 -> 14x14
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Block 5: 14x14 -> 7x7
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Final projection
        self.projection = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through efficient encoder.
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Encoded features (B, output_dim)
        """
        # Handle temporal dimension
        temporal = False
        if x.dim() == 5:
            temporal = True
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
        
        # Convolutional features
        features = self.conv_layers(x)
        
        # Global pooling
        features = self.global_pool(features)
        features = features.view(features.size(0), -1)
        
        # Projection
        features = self.projection(features)
        
        # Restore temporal dimension
        if temporal:
            features = features.view(B, T, -1)
        
        return features


def build_image_encoder(config: dict) -> nn.Module:
    """
    Build image encoder from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Image encoder module
    """
    encoder_type = config.get('type', 'resnet18')
    
    if encoder_type in ['resnet18', 'resnet34', 'resnet50']:
        return ImageEncoder(
            encoder_type=encoder_type,
            pretrained=config.get('pretrained', True),
            freeze_layers=config.get('freeze_layers', 0),
            output_dim=config.get('output_dim', 256)
        )
    elif encoder_type == 'efficient':
        return EfficientImageEncoder(
            input_channels=config.get('input_channels', 3),
            output_dim=config.get('output_dim', 256)
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
