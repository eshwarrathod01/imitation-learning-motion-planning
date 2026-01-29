"""
Behavior Cloning algorithm implementation.
Supervised learning from expert demonstrations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import numpy as np
from pathlib import Path

from ..common.logger import Logger
from ..common.utils import save_checkpoint, load_checkpoint, format_time
from ..models.policy_net import PolicyNetwork


class BehaviorCloning:
    """Behavior Cloning trainer."""
    
    def __init__(
        self,
        policy: PolicyNetwork,
        config: dict,
        logger: Logger,
        device: torch.device
    ):
        """
        Initialize BC trainer.
        
        Args:
            policy: Policy network
            config: Training configuration
            logger: Logger instance
            device: Training device
        """
        self.policy = policy.to(device)
        self.config = config
        self.logger = logger
        self.device = device
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.policy.parameters(),
            lr=config.get('learning_rate', 0.0003),
            weight_decay=config.get('weight_decay', 0.0001)
        )
        
        # Setup learning rate scheduler
        scheduler_config = config.get('scheduler', {})
        if scheduler_config.get('type') == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.get('num_epochs', 100),
                eta_min=scheduler_config.get('min_lr', 1e-5)
            )
        else:
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        
        # Loss function
        loss_config = config.get('loss', {})
        self.loss_type = loss_config.get('type', 'mse')
        self.steering_weight = loss_config.get('steering_weight', 1.0)
        self.throttle_weight = loss_config.get('throttle_weight', 1.0)
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Checkpointing
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints/bc'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def compute_loss(
        self,
        pred_actions: torch.Tensor,
        true_actions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.
        
        Args:
            pred_actions: Predicted actions (B, action_dim)
            true_actions: Ground truth actions (B, action_dim)
            
        Returns:
            Dictionary of losses
        """
        if self.loss_type == 'mse':
            # Separate steering and throttle losses
            steering_loss = nn.functional.mse_loss(
                pred_actions[:, 0],
                true_actions[:, 0]
            )
            throttle_loss = nn.functional.mse_loss(
                pred_actions[:, 1],
                true_actions[:, 1]
            )
            
            # Weighted combination
            total_loss = (
                self.steering_weight * steering_loss +
                self.throttle_weight * throttle_loss
            )
            
        elif self.loss_type == 'l1':
            steering_loss = nn.functional.l1_loss(
                pred_actions[:, 0],
                true_actions[:, 0]
            )
            throttle_loss = nn.functional.l1_loss(
                pred_actions[:, 1],
                true_actions[:, 1]
            )
            
            total_loss = (
                self.steering_weight * steering_loss +
                self.throttle_weight * throttle_loss
            )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return {
            'total_loss': total_loss,
            'steering_loss': steering_loss,
            'throttle_loss': throttle_loss
        }
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Dictionary of average losses
        """
        self.policy.train()
        
        total_losses = []
        steering_losses = []
        throttle_losses = []
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            observations = {}
            if 'image' in batch:
                observations['image'] = batch['image'].to(self.device)
            if 'lidar' in batch:
                observations['lidar'] = batch['lidar'].to(self.device)
            if 'state' in batch:
                observations['state'] = batch['state'].to(self.device)
            
            true_actions = batch['action'].to(self.device)
            
            # Forward pass
            pred_actions, _ = self.policy(observations)
            
            # Compute loss
            losses = self.compute_loss(pred_actions, true_actions)
            
            # Backward pass
            self.optimizer.zero_grad()
            losses['total_loss'].backward()
            
            # Gradient clipping
            if self.config.get('gradient_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.config['gradient_clip']
                )
            
            self.optimizer.step()
            
            # Log
            total_losses.append(losses['total_loss'].item())
            steering_losses.append(losses['steering_loss'].item())
            throttle_losses.append(losses['throttle_loss'].item())
            
            if batch_idx % self.config.get('log_frequency', 50) == 0:
                self.logger.log_scalar(
                    'train/loss',
                    losses['total_loss'].item(),
                    self.global_step
                )
                self.logger.log_scalar(
                    'train/steering_loss',
                    losses['steering_loss'].item(),
                    self.global_step
                )
                self.logger.log_scalar(
                    'train/throttle_loss',
                    losses['throttle_loss'].item(),
                    self.global_step
                )
            
            self.global_step += 1
        
        return {
            'total_loss': np.mean(total_losses),
            'steering_loss': np.mean(steering_losses),
            'throttle_loss': np.mean(throttle_losses)
        }
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate on validation set.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        self.policy.eval()
        
        total_losses = []
        steering_losses = []
        throttle_losses = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                observations = {}
                if 'image' in batch:
                    observations['image'] = batch['image'].to(self.device)
                if 'lidar' in batch:
                    observations['lidar'] = batch['lidar'].to(self.device)
                if 'state' in batch:
                    observations['state'] = batch['state'].to(self.device)
                
                true_actions = batch['action'].to(self.device)
                
                # Forward pass
                pred_actions, _ = self.policy(observations)
                
                # Compute loss
                losses = self.compute_loss(pred_actions, true_actions)
                
                total_losses.append(losses['total_loss'].item())
                steering_losses.append(losses['steering_loss'].item())
                throttle_losses.append(losses['throttle_loss'].item())
        
        return {
            'total_loss': np.mean(total_losses),
            'steering_loss': np.mean(steering_losses),
            'throttle_loss': np.mean(throttle_losses)
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: Optional[int] = None
    ) -> None:
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            num_epochs: Number of epochs (overrides config)
        """
        if num_epochs is None:
            num_epochs = self.config.get('num_epochs', 100)
        
        self.logger.info(f"Starting Behavior Cloning training for {num_epochs} epochs")
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            self.logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_metrics['total_loss']:.4f}"
            )
            
            # Validate
            if val_loader is not None and \
               epoch % self.config.get('validation_frequency', 5) == 0:
                val_metrics = self.validate(val_loader)
                self.logger.info(
                    f"Validation Loss: {val_metrics['total_loss']:.4f}"
                )
                
                # Log to tensorboard
                self.logger.log_scalar(
                    'val/loss',
                    val_metrics['total_loss'],
                    self.global_step
                )
                
                # Save best model
                if val_metrics['total_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['total_loss']
                    self.save_checkpoint(is_best=True)
            
            # Step scheduler
            self.scheduler.step()
            
            # Save checkpoint
            if epoch % self.config.get('save_frequency', 10) == 0:
                self.save_checkpoint()
        
        self.logger.info("Training completed!")
    
    def save_checkpoint(self, is_best: bool = False) -> None:
        """Save model checkpoint."""
        state = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        filename = 'best_model.pth' if is_best else f'checkpoint_epoch_{self.epoch}.pth'
        save_checkpoint(state, str(self.checkpoint_dir), filename, is_best)
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint."""
        checkpoint = load_checkpoint(
            checkpoint_path,
            self.policy,
            self.optimizer,
            self.device
        )
        
        self.epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
