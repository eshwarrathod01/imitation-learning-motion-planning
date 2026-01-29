"""
State encoder for vehicle state vectors.
Simple MLP encoder for low-dimensional state information.
"""

import torch
import torch.nn as nn
from typing import List


class StateEncoder(nn.Module):
    """MLP encoder for vehicle state vectors."""
    
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dims: List[int] = [64, 128],
        output_dim: int = 128,
        activation: str = "relu",
        use_batch_norm: bool = True,
        dropout: float = 0.1
    ):
        """
        Initialize state encoder.
        
        Args:
            input_dim: Input state dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output feature dimension
            activation: Activation function ('relu', 'elu', 'tanh')
            use_batch_norm: Whether to use batch normalization
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif activation == "elu":
                layers.append(nn.ELU(inplace=True))
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.ReLU(inplace=True))
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through state encoder.
        
        Args:
            x: Input state vector (B, input_dim) or (B, T, input_dim) for temporal
            
        Returns:
            Encoded features (B, output_dim) or (B, T, output_dim)
        """
        # Handle temporal dimension
        temporal = False
        if x.dim() == 3:
            temporal = True
            B, T, D = x.shape
            x = x.view(B * T, D)
        
        # Encode
        features = self.encoder(x)
        
        # Restore temporal dimension
        if temporal:
            features = features.view(B, T, -1)
        
        return features


class RecurrentStateEncoder(nn.Module):
    """Recurrent encoder for temporal state sequences."""
    
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 128,
        output_dim: int = 128,
        num_layers: int = 2,
        rnn_type: str = "gru",
        dropout: float = 0.1
    ):
        """
        Initialize recurrent state encoder.
        
        Args:
            input_dim: Input state dimension
            hidden_dim: RNN hidden dimension
            output_dim: Output feature dimension
            num_layers: Number of RNN layers
            rnn_type: Type of RNN ('gru', 'lstm')
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rnn_type = rnn_type
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Recurrent layer
        if rnn_type == "gru":
            self.rnn = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0
            )
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0
            )
        else:
            raise ValueError(f"Unknown RNN type: {rnn_type}")
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor, hidden=None) -> tuple:
        """
        Forward pass through recurrent encoder.
        
        Args:
            x: Input state sequence (B, T, input_dim)
            hidden: Optional hidden state
            
        Returns:
            Tuple of (encoded features (B, T, output_dim), final hidden state)
        """
        # Project input
        x = self.input_proj(x)
        
        # Apply RNN
        if hidden is None:
            output, hidden = self.rnn(x)
        else:
            output, hidden = self.rnn(x, hidden)
        
        # Project output
        features = self.output_proj(output)
        
        return features, hidden


def build_state_encoder(config: dict) -> nn.Module:
    """
    Build state encoder from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        State encoder module
    """
    encoder_type = config.get('type', 'mlp')
    
    if encoder_type == 'mlp':
        return StateEncoder(
            input_dim=config.get('input_dim', 8),
            hidden_dims=config.get('hidden_dims', [64, 128]),
            output_dim=config.get('output_dim', 128),
            activation=config.get('activation', 'relu'),
            use_batch_norm=config.get('use_batch_norm', True),
            dropout=config.get('dropout', 0.1)
        )
    elif encoder_type == 'recurrent':
        return RecurrentStateEncoder(
            input_dim=config.get('input_dim', 8),
            hidden_dim=config.get('hidden_dim', 128),
            output_dim=config.get('output_dim', 128),
            num_layers=config.get('num_layers', 2),
            rnn_type=config.get('rnn_type', 'gru'),
            dropout=config.get('dropout', 0.1)
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
