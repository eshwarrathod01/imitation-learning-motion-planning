"""
Unit tests for policy network shapes and forward pass.
"""

import torch
import pytest
from src.models.policy_net import PolicyNetwork
from src.models.encoders.image_encoder import ImageEncoder
from src.models.encoders.lidar_encoder import PointNetEncoder
from src.models.encoders.state_encoder import StateEncoder


def test_image_encoder_shape():
    """Test image encoder output shape."""
    encoder = ImageEncoder(encoder_type='resnet18', output_dim=256)
    
    # Single image
    x = torch.randn(2, 3, 224, 224)
    out = encoder(x)
    assert out.shape == (2, 256)
    
    # Temporal images
    x_temporal = torch.randn(2, 5, 3, 224, 224)
    out_temporal = encoder(x_temporal)
    assert out_temporal.shape == (2, 5, 256)


def test_lidar_encoder_shape():
    """Test LiDAR encoder output shape."""
    encoder = PointNetEncoder(input_channels=4, output_dim=256)
    
    x = torch.randn(2, 10000, 4)
    out = encoder(x)
    assert out.shape == (2, 256)


def test_state_encoder_shape():
    """Test state encoder output shape."""
    encoder = StateEncoder(input_dim=8, hidden_dims=[64, 128], output_dim=128)
    
    # Single state
    x = torch.randn(2, 8)
    out = encoder(x)
    assert out.shape == (2, 128)
    
    # Temporal states
    x_temporal = torch.randn(2, 5, 8)
    out_temporal = encoder(x_temporal)
    assert out_temporal.shape == (2, 5, 128)


def test_policy_network_forward():
    """Test full policy network forward pass."""
    # Configuration
    image_config = {'type': 'resnet18', 'pretrained': False, 'output_dim': 256}
    lidar_config = {'type': 'pointnet', 'input_channels': 4, 'output_dim': 256}
    state_config = {'input_dim': 8, 'hidden_dims': [64, 128], 'output_dim': 128}
    
    policy = PolicyNetwork(
        image_encoder_config=image_config,
        lidar_encoder_config=lidar_config,
        state_encoder_config=state_config,
        latent_dim=640,
        hidden_dims=[512, 256, 128],
        action_dim=2
    )
    
    # Create observations
    obs = {
        'image': torch.randn(2, 3, 224, 224),
        'lidar': torch.randn(2, 10000, 4),
        'state': torch.randn(2, 8)
    }
    
    # Forward pass
    actions, hidden = policy(obs)
    
    assert actions.shape == (2, 2)
    assert torch.all(actions >= -1.0) and torch.all(actions <= 1.0)


def test_policy_network_missing_modality():
    """Test policy with missing modality."""
    image_config = {'type': 'resnet18', 'pretrained': False, 'output_dim': 256}
    state_config = {'input_dim': 8, 'hidden_dims': [64, 128], 'output_dim': 128}
    
    policy = PolicyNetwork(
        image_encoder_config=image_config,
        lidar_encoder_config=None,  # No LiDAR
        state_encoder_config=state_config,
        latent_dim=384,
        action_dim=2
    )
    
    obs = {
        'image': torch.randn(2, 3, 224, 224),
        'state': torch.randn(2, 8)
    }
    
    actions, _ = policy(obs)
    assert actions.shape == (2, 2)


def test_policy_temporal_smoothing():
    """Test policy with temporal smoothing (GRU)."""
    state_config = {'input_dim': 8, 'hidden_dims': [64, 128], 'output_dim': 128}
    
    policy = PolicyNetwork(
        image_encoder_config=None,
        lidar_encoder_config=None,
        state_encoder_config=state_config,
        latent_dim=128,
        action_dim=2,
        temporal_smoothing=True,
        gru_hidden=64
    )
    
    obs = {'state': torch.randn(2, 8)}
    
    # First forward pass
    actions1, hidden1 = policy(obs, hidden=None)
    assert actions1.shape == (2, 2)
    assert hidden1 is not None
    
    # Second forward pass with hidden state
    actions2, hidden2 = policy(obs, hidden=hidden1)
    assert actions2.shape == (2, 2)
    
    # Actions should be different due to hidden state
    assert not torch.allclose(actions1, actions2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
