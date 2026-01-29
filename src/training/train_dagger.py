"""
Main training script for DAgger.
"""

import argparse
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.common.config import load_config, load_configs
from src.common.logger import setup_experiment_logging
from src.common.utils import set_random_seed, get_device

from src.datasets.rosbag_dataset import RosbagDataset
from src.datasets.multimodal_dataset import (
    MultiModalDataset,
    DAggerDataset,
    create_train_val_split,
    collate_multimodal_batch
)
from src.datasets.transforms import ImageTransform, LiDARTransform, StateTransform

from src.models.policy_net import build_policy_network
from src.algorithms.behavior_cloning import BehaviorCloning
from src.algorithms.dagger import DAgger
from src.algorithms.rollout import PolicyRollout


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train DAgger policy')
    parser.add_argument('--config', type=str, default='configs/dagger.yaml',
                        help='Path to DAgger configuration file')
    parser.add_argument('--data-dir', type=str, default='data/demonstrations',
                        help='Path to initial demonstration data')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seed
    set_random_seed(args.seed)
    
    # Setup logging
    logger = setup_experiment_logging(
        experiment_name='dagger_training',
        base_dir=config.training.log_dir,
        config=config.to_dict()
    )
    
    logger.info("Starting DAgger training")
    logger.info(f"Configuration: {args.config}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"DAgger iterations: {config.training.num_iterations}")
    
    # Get device
    device = get_device(cuda=(args.device == 'cuda'))
    
    # Load initial dataset
    logger.info("Loading initial demonstration dataset...")
    
    base_dataset = RosbagDataset(
        data_dir=args.data_dir,
        temporal_context=config.dataset.temporal_context,
        subsample_factor=config.dataset.subsample_factor
    )
    
    # Create transforms
    image_transform = ImageTransform(
        resize=(224, 224),
        augment=config.dataset.augmentation
    )
    
    lidar_transform = LiDARTransform(
        max_points=50000,
        normalize=True,
        augment=config.dataset.augmentation
    )
    
    state_transform = StateTransform(normalize=True)
    
    # Wrap in multi-modal dataset
    initial_dataset = MultiModalDataset(
        base_dataset=base_dataset,
        image_transform=image_transform,
        lidar_transform=lidar_transform,
        state_transform=state_transform,
        normalize_actions=True
    )
    
    # Create DAgger dataset
    aggregation_strategy = config.training.aggregation.strategy
    max_size = config.training.aggregation.max_dataset_size
    
    dagger_dataset = DAggerDataset(
        initial_dataset=initial_dataset,
        aggregation_strategy=aggregation_strategy,
        max_size=max_size
    )
    
    logger.info(f"Initial dataset size: {len(initial_dataset)}")
    
    # Create validation split
    _, val_dataset = create_train_val_split(
        initial_dataset,
        val_split=0.15,
        seed=args.seed
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        collate_fn=collate_multimodal_batch
    )
    
    # Build policy network
    logger.info("Building policy network...")
    policy = build_policy_network(config.to_dict())
    
    # Create BC trainer
    bc_trainer = BehaviorCloning(
        policy=policy,
        config=config.training.to_dict(),
        logger=logger,
        device=device
    )
    
    # Load checkpoint if provided
    if args.checkpoint:
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        bc_trainer.load_checkpoint(args.checkpoint)
    
    # Create rollout manager
    logger.info("Setting up rollout manager...")
    
    # In practice, this would connect to ROS/Gazebo
    # For now, we create a placeholder
    rollout_manager = PolicyRollout(
        config=config.simulation.to_dict(),
        device=device,
        expert_controller=None  # Would load expert controller here
    )
    
    # Create DAgger trainer
    dagger_trainer = DAgger(
        policy_trainer=bc_trainer,
        rollout_manager=rollout_manager,
        config=config.training.to_dict(),
        logger=logger
    )
    
    # Train with DAgger
    logger.info("Starting DAgger training loop...")
    dagger_trainer.train(
        initial_dataset=dagger_dataset,
        val_loader=val_loader
    )
    
    logger.info("DAgger training completed!")
    logger.close()


if __name__ == '__main__':
    main()
