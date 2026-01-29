"""
Main training script for Behavior Cloning.
"""

import argparse
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.common.config import load_config
from src.common.logger import setup_experiment_logging
from src.common.utils import set_random_seed, get_device
from src.common.seeding import worker_init_fn

from src.datasets.rosbag_dataset import RosbagDataset
from src.datasets.multimodal_dataset import MultiModalDataset, create_train_val_split, collate_multimodal_batch
from src.datasets.transforms import ImageTransform, LiDARTransform, StateTransform

from src.models.policy_net import build_policy_network
from src.algorithms.behavior_cloning import BehaviorCloning


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Behavior Cloning policy')
    parser.add_argument('--config', type=str, default='configs/bc.yaml',
                        help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default='data/demonstrations',
                        help='Path to demonstration data')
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
        experiment_name='bc_training',
        base_dir=config.training.log_dir,
        config=config.to_dict()
    )
    
    logger.info("Starting Behavior Cloning training")
    logger.info(f"Configuration: {args.config}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Random seed: {args.seed}")
    
    # Get device
    device = get_device(cuda=(args.device == 'cuda'))
    
    # Load dataset
    logger.info("Loading dataset...")
    
    # Create base dataset
    base_dataset = RosbagDataset(
        data_dir=args.data_dir,
        temporal_context=config.dataset.temporal_context,
        subsample_factor=config.dataset.subsample_factor
    )
    
    # Create transforms
    image_transform = None
    if hasattr(config.model, 'image_encoder'):
        image_transform = ImageTransform(
            resize=tuple(config.sensors.camera.preprocessing.resize),
            mean=tuple(config.sensors.camera.preprocessing.mean),
            std=tuple(config.sensors.camera.preprocessing.std),
            augment=config.dataset.augmentation
        )
    
    lidar_transform = None
    if hasattr(config.model, 'lidar_encoder'):
        lidar_transform = LiDARTransform(
            max_points=50000,
            normalize=True,
            augment=config.dataset.augmentation
        )
    
    state_transform = None
    if hasattr(config.model, 'state_encoder'):
        state_transform = StateTransform(normalize=True)
    
    # Wrap in multi-modal dataset
    dataset = MultiModalDataset(
        base_dataset=base_dataset,
        image_transform=image_transform,
        lidar_transform=lidar_transform,
        state_transform=state_transform,
        normalize_actions=True
    )
    
    # Split into train/val
    train_dataset, val_dataset = create_train_val_split(
        dataset,
        val_split=config.training.validation_split,
        shuffle=config.dataset.shuffle,
        seed=args.seed
    )
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
        collate_fn=collate_multimodal_batch,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, args.seed)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
        collate_fn=collate_multimodal_batch
    )
    
    # Build policy network
    logger.info("Building policy network...")
    policy = build_policy_network(config.model.to_dict())
    
    logger.info(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")
    
    # Create BC trainer
    trainer = BehaviorCloning(
        policy=policy,
        config=config.training.to_dict(),
        logger=logger,
        device=device
    )
    
    # Load checkpoint if provided
    if args.checkpoint:
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        trainer.load_checkpoint(args.checkpoint)
    
    # Train
    logger.info("Starting training loop...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.training.num_epochs
    )
    
    logger.info("Training completed!")
    logger.close()


if __name__ == '__main__':
    main()
