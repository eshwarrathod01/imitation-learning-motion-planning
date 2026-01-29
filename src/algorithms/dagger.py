"""
DAgger (Dataset Aggregation) algorithm implementation.
Iteratively improves policy by collecting expert labels on policy rollouts.
"""

import torch
from torch.utils.data import DataLoader, ConcatDataset
from typing import Dict, Optional
import numpy as np
from pathlib import Path

from .behavior_cloning import BehaviorCloning
from .rollout import PolicyRollout
from ..datasets.multimodal_dataset import DAggerDataset
from ..common.logger import Logger


class DAgger:
    """DAgger algorithm trainer."""
    
    def __init__(
        self,
        policy_trainer: BehaviorCloning,
        rollout_manager: PolicyRollout,
        config: dict,
        logger: Logger
    ):
        """
        Initialize DAgger trainer.
        
        Args:
            policy_trainer: Behavior cloning trainer
            rollout_manager: Rollout manager for collecting data
            config: DAgger configuration
            logger: Logger instance
        """
        self.policy_trainer = policy_trainer
        self.rollout_manager = rollout_manager
        self.config = config
        self.logger = logger
        
        # DAgger parameters
        self.num_iterations = config.get('num_iterations', 10)
        self.episodes_per_iteration = config.get('rollout', {}).get(
            'episodes_per_iteration', 50
        )
        
        # Beta schedule for expert mixing
        beta_config = config.get('beta_schedule', {})
        self.beta_initial = beta_config.get('initial', 1.0)
        self.beta_final = beta_config.get('final', 0.0)
        self.beta_decay = beta_config.get('decay', 'exponential')
        
        # Data paths
        self.dagger_data_path = Path(config.get('dagger_data_path', 'data/dagger'))
        self.dagger_data_path.mkdir(parents=True, exist_ok=True)
        
        # Current iteration
        self.iteration = 0
    
    def get_beta(self, iteration: int) -> float:
        """
        Compute beta (expert mixing ratio) for current iteration.
        
        Args:
            iteration: Current iteration number
            
        Returns:
            Beta value
        """
        if self.beta_decay == 'linear':
            beta = self.beta_initial - \
                   (self.beta_initial - self.beta_final) * \
                   (iteration / max(self.num_iterations - 1, 1))
        elif self.beta_decay == 'exponential':
            decay_rate = np.log(self.beta_final / self.beta_initial) / \
                        max(self.num_iterations - 1, 1)
            beta = self.beta_initial * np.exp(decay_rate * iteration)
        else:
            beta = self.beta_initial
        
        return max(beta, self.beta_final)
    
    def train(
        self,
        initial_dataset: DAggerDataset,
        val_loader: Optional[DataLoader] = None
    ) -> None:
        """
        Main DAgger training loop.
        
        Args:
            initial_dataset: Initial expert demonstration dataset
            val_loader: Validation data loader
        """
        self.logger.info(f"Starting DAgger training for {self.num_iterations} iterations")
        
        # Aggregated dataset starts with expert demonstrations
        aggregated_dataset = initial_dataset
        
        for iteration in range(self.num_iterations):
            self.iteration = iteration
            beta = self.get_beta(iteration)
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"DAgger Iteration {iteration+1}/{self.num_iterations}")
            self.logger.info(f"Beta (expert mixing): {beta:.3f}")
            self.logger.info(f"Dataset size: {len(aggregated_dataset)}")
            self.logger.info(f"{'='*60}\n")
            
            # Step 1: Train policy on aggregated dataset
            self.logger.info("Step 1: Training policy on aggregated dataset...")
            
            train_loader = DataLoader(
                aggregated_dataset,
                batch_size=self.config.get('batch_size', 64),
                shuffle=True,
                num_workers=self.config.get('num_workers', 4),
                pin_memory=True
            )
            
            num_epochs = self.config.get('num_epochs_per_iteration', 20)
            self.policy_trainer.train(train_loader, val_loader, num_epochs)
            
            # Step 2: Collect rollouts with current policy
            if iteration < self.num_iterations - 1:  # Skip on last iteration
                self.logger.info(
                    f"\nStep 2: Collecting {self.episodes_per_iteration} "
                    f"policy rollouts with expert labels..."
                )
                
                new_dataset = self.rollout_manager.collect_dagger_data(
                    policy=self.policy_trainer.policy,
                    num_episodes=self.episodes_per_iteration,
                    beta=beta,
                    save_path=self.dagger_data_path / f"iteration_{iteration}"
                )
                
                # Step 3: Aggregate datasets
                self.logger.info("Step 3: Aggregating datasets...")
                aggregated_dataset.add_dataset(new_dataset)
                
                # Log iteration metrics
                self.logger.log_scalar(
                    'dagger/beta',
                    beta,
                    iteration
                )
                self.logger.log_scalar(
                    'dagger/dataset_size',
                    len(aggregated_dataset),
                    iteration
                )
        
        self.logger.info("\nDAgger training completed!")
        
        # Save final model
        self.policy_trainer.save_checkpoint(is_best=True)
