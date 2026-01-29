"""
Value network for estimating state values (optional, for future RL extensions).
"""

import torch
import torch.nn as nn
from typing import Dict, List
from .policy_net import PolicyNetwork


class ValueNetwork(nn.Module):
    """Value network for state value estimation."""
    
    def __init__(
        self,
        feature_extractor: PolicyNetwork,
        hidden_dims: List[int] = [256, 128],
        activation: str = "relu",
        dropout: float = 0.1
    ):
        """
        Initialize value network.
        
        Args:
            feature_extractor: Shared feature extractor (policy network)
            hidden_dims: Hidden layer dimensions for value head
            activation: Activation function
            dropout: Dropout probability
        """
        super().__init__()
        
        self.feature_extractor = feature_extractor
        
        # Get latent dimension from fusion layer
        latent_dim = feature_extractor.fusion[0].out_features
        
        # Value head
        value_layers = []
        prev_dim = latent_dim
        
        for hidden_dim in hidden_dims:
            value_layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if activation == "relu":
                value_layers.append(nn.ReLU(inplace=True))
            elif activation == "elu":
                value_layers.append(nn.ELU(inplace=True))
            elif activation == "tanh":
                value_layers.append(nn.Tanh())
            
            value_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer (scalar value)
        value_layers.append(nn.Linear(prev_dim, 1))
        
        self.value_head = nn.Sequential(*value_layers)
    
    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through value network.
        
        Args:
            observations: Dictionary of sensor observations
            
        Returns:
            State value estimates (B, 1)
        """
        # Extract features
        features = self.feature_extractor.get_features(observations)
        
        # Compute value
        value = self.value_head(features)
        
        return value


class QNetwork(nn.Module):
    """Q-network for action-value estimation."""
    
    def __init__(
        self,
        feature_extractor: PolicyNetwork,
        action_dim: int = 2,
        hidden_dims: List[int] = [256, 128],
        activation: str = "relu",
        dropout: float = 0.1
    ):
        """
        Initialize Q-network.
        
        Args:
            feature_extractor: Shared feature extractor
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
            activation: Activation function
            dropout: Dropout probability
        """
        super().__init__()
        
        self.feature_extractor = feature_extractor
        self.action_dim = action_dim
        
        # Get latent dimension
        latent_dim = feature_extractor.fusion[0].out_features
        
        # Q-network takes state features and actions as input
        q_layers = []
        prev_dim = latent_dim + action_dim
        
        for hidden_dim in hidden_dims:
            q_layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if activation == "relu":
                q_layers.append(nn.ReLU(inplace=True))
            elif activation == "elu":
                q_layers.append(nn.ELU(inplace=True))
            
            q_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output Q-value
        q_layers.append(nn.Linear(prev_dim, 1))
        
        self.q_head = nn.Sequential(*q_layers)
    
    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through Q-network.
        
        Args:
            observations: Dictionary of sensor observations
            actions: Actions (B, action_dim)
            
        Returns:
            Q-values (B, 1)
        """
        # Extract features
        features = self.feature_extractor.get_features(observations)
        
        # Concatenate with actions
        q_input = torch.cat([features, actions], dim=-1)
        
        # Compute Q-value
        q_value = self.q_head(q_input)
        
        return q_value
