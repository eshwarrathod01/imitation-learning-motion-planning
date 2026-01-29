"""
Policy runner for inference and evaluation (non-ROS).
"""

import torch
import numpy as np
from typing import Dict, Optional
from pathlib import Path

from ..models.policy_net import PolicyNetwork
from ..common.config import load_config
from ..common.utils import load_checkpoint


class PolicyRunner:
    """Run trained policy for inference."""
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: Optional[torch.device] = None
    ):
        """
        Initialize policy runner.
        
        Args:
            checkpoint_path: Path to model checkpoint
            config_path: Path to configuration file (optional)
            device: Device for inference
        """
        self.checkpoint_path = Path(checkpoint_path)
        
        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Load configuration
        if config_path is None:
            # Try to load config from checkpoint directory
            config_path = self.checkpoint_path.parent.parent.parent / 'configs' / 'bc.yaml'
        
        self.config = load_config(str(config_path))
        
        # Load policy
        self.policy = self._load_policy()
        self.policy.eval()
        
        # State
        self.hidden = None
    
    def _load_policy(self) -> PolicyNetwork:
        """Load policy from checkpoint."""
        from ..models.policy_net import build_policy_network
        
        policy = build_policy_network(self.config.to_dict())
        
        checkpoint = load_checkpoint(
            str(self.checkpoint_path),
            policy,
            device=self.device
        )
        
        print(f"Loaded policy from {self.checkpoint_path}")
        print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"Best validation loss: {checkpoint.get('best_val_loss', 'unknown')}")
        
        return policy
    
    def predict(
        self,
        observations: Dict[str, torch.Tensor],
        deterministic: bool = True
    ) -> np.ndarray:
        """
        Predict action from observations.
        
        Args:
            observations: Dictionary of observations
            deterministic: Whether to use deterministic policy
            
        Returns:
            Action array
        """
        with torch.no_grad():
            # Ensure observations are on correct device
            obs = {}
            for key, value in observations.items():
                if isinstance(value, torch.Tensor):
                    obs[key] = value.to(self.device)
                else:
                    obs[key] = torch.from_numpy(value).float().to(self.device)
                
                # Add batch dimension if needed
                if obs[key].dim() == len(obs[key].shape):
                    if key == 'image' and obs[key].dim() == 3:
                        obs[key] = obs[key].unsqueeze(0)
                    elif key == 'lidar' and obs[key].dim() == 2:
                        obs[key] = obs[key].unsqueeze(0)
                    elif key == 'state' and obs[key].dim() == 1:
                        obs[key] = obs[key].unsqueeze(0)
            
            # Forward pass
            actions, self.hidden = self.policy(obs, self.hidden)
            actions = actions.cpu().numpy()
            
            # Remove batch dimension
            if actions.shape[0] == 1:
                actions = actions[0]
        
        return actions
    
    def reset(self) -> None:
        """Reset policy state (for recurrent policies)."""
        self.hidden = None
    
    def __call__(self, observations: Dict[str, torch.Tensor]) -> np.ndarray:
        """Callable interface for prediction."""
        return self.predict(observations)
