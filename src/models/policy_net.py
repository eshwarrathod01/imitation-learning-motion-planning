"""
Policy network with multi-modal fusion.
Combines image, LiDAR, and state encoders to produce driving actions.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, List
from src.models.encoders.image_encoder import build_image_encoder
from src.models.encoders.lidar_encoder import build_lidar_encoder
from src.models.encoders.state_encoder import build_state_encoder


class PolicyNetwork(nn.Module):
    """Multi-modal policy network for autonomous driving."""
    
    def __init__(
        self,
        image_encoder_config: Optional[dict] = None,
        lidar_encoder_config: Optional[dict] = None,
        state_encoder_config: Optional[dict] = None,
        latent_dim: int = 640,
        hidden_dims: List[int] = [512, 256, 128],
        action_dim: int = 2,
        activation: str = "relu",
        dropout: float = 0.1,
        temporal_smoothing: bool = False,
        gru_hidden: int = 128
    ):
        """
        Initialize policy network.
        
        Args:
            image_encoder_config: Configuration for image encoder
            lidar_encoder_config: Configuration for LiDAR encoder
            state_encoder_config: Configuration for state encoder
            latent_dim: Dimension of fused latent representation
            hidden_dims: List of hidden layer dimensions for policy head
            action_dim: Output action dimension (steering, throttle)
            activation: Activation function
            dropout: Dropout probability
            temporal_smoothing: Whether to use GRU for temporal smoothing
            gru_hidden: GRU hidden dimension
        """
        super().__init__()
        
        self.action_dim = action_dim
        self.temporal_smoothing = temporal_smoothing
        
        # Build encoders
        self.has_image = image_encoder_config is not None
        self.has_lidar = lidar_encoder_config is not None
        self.has_state = state_encoder_config is not None
        
        if self.has_image:
            self.image_encoder = build_image_encoder(image_encoder_config)
        
        if self.has_lidar:
            self.lidar_encoder = build_lidar_encoder(lidar_encoder_config)
        
        if self.has_state:
            self.state_encoder = build_state_encoder(state_encoder_config)
        
        # Compute actual latent dimension based on enabled encoders
        actual_latent_dim = 0
        if self.has_image:
            actual_latent_dim += image_encoder_config['output_dim']
        if self.has_lidar:
            actual_latent_dim += lidar_encoder_config['output_dim']
        if self.has_state:
            actual_latent_dim += state_encoder_config['output_dim']
        
        if actual_latent_dim == 0:
            raise ValueError("At least one encoder must be enabled")
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(actual_latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Temporal smoothing (optional)
        if temporal_smoothing:
            self.gru = nn.GRU(latent_dim, gru_hidden, batch_first=True)
            policy_input_dim = gru_hidden
        else:
            self.gru = None
            policy_input_dim = latent_dim
        
        # Policy head
        policy_layers = []
        prev_dim = policy_input_dim
        
        for hidden_dim in hidden_dims:
            policy_layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if activation == "relu":
                policy_layers.append(nn.ReLU(inplace=True))
            elif activation == "elu":
                policy_layers.append(nn.ELU(inplace=True))
            elif activation == "tanh":
                policy_layers.append(nn.Tanh())
            
            policy_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        policy_layers.append(nn.Linear(prev_dim, action_dim))
        policy_layers.append(nn.Tanh())  # Bound actions to [-1, 1]
        
        self.policy_head = nn.Sequential(*policy_layers)
    
    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        hidden: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        Forward pass through policy network.
        
        Args:
            observations: Dictionary containing sensor observations
                - 'image': (B, C, H, W) or (B, T, C, H, W)
                - 'lidar': (B, N, C) or (B, T, N, C)
                - 'state': (B, D) or (B, T, D)
            hidden: Optional GRU hidden state
            
        Returns:
            Tuple of (actions, new hidden state)
        """
        features = []
        
        # Encode image
        if self.has_image and 'image' in observations:
            image_features = self.image_encoder(observations['image'])
            features.append(image_features)
        
        # Encode LiDAR
        if self.has_lidar and 'lidar' in observations:
            lidar_features = self.lidar_encoder(observations['lidar'])
            features.append(lidar_features)
        
        # Encode state
        if self.has_state and 'state' in observations:
            state_features = self.state_encoder(observations['state'])
            features.append(state_features)
        
        # Concatenate features
        if not features:
            raise ValueError("No valid observations provided")
        
        fused = torch.cat(features, dim=-1)
        
        # Fusion layer
        latent = self.fusion(fused)
        
        # Temporal smoothing
        new_hidden = None
        if self.temporal_smoothing and self.gru is not None:
            if latent.dim() == 2:
                latent = latent.unsqueeze(1)  # Add temporal dimension
            
            latent, new_hidden = self.gru(latent, hidden)
            latent = latent.squeeze(1) if latent.size(1) == 1 else latent
        
        # Policy head
        actions = self.policy_head(latent)
        
        return actions, new_hidden
    
    def get_features(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extract fused features without computing actions.
        
        Args:
            observations: Dictionary of observations
            
        Returns:
            Fused latent features
        """
        features = []
        
        if self.has_image and 'image' in observations:
            image_features = self.image_encoder(observations['image'])
            features.append(image_features)
        
        if self.has_lidar and 'lidar' in observations:
            lidar_features = self.lidar_encoder(observations['lidar'])
            features.append(lidar_features)
        
        if self.has_state and 'state' in observations:
            state_features = self.state_encoder(observations['state'])
            features.append(state_features)
        
        fused = torch.cat(features, dim=-1)
        latent = self.fusion(fused)
        
        return latent


def build_policy_network(config: dict) -> PolicyNetwork:
    """
    Build policy network from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Policy network
    """
    return PolicyNetwork(
        image_encoder_config=config.get('image_encoder'),
        lidar_encoder_config=config.get('lidar_encoder'),
        state_encoder_config=config.get('state_encoder'),
        latent_dim=config.get('policy', {}).get('latent_dim', 640),
        hidden_dims=config.get('policy', {}).get('hidden_dims', [512, 256, 128]),
        action_dim=config.get('policy', {}).get('action_dim', 2),
        activation=config.get('policy', {}).get('activation', 'relu'),
        dropout=config.get('policy', {}).get('dropout', 0.1),
        temporal_smoothing=config.get('policy', {}).get('temporal_smoothing', False),
        gru_hidden=config.get('policy', {}).get('gru_hidden', 128)
    )
