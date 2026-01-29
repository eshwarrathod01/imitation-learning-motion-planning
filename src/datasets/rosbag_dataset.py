"""
ROS bag dataset loader for imitation learning.
Converts ROS bag files into PyTorch datasets.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pickle
from PIL import Image
import io


class RosbagDataset(Dataset):
    """
    Dataset for loading expert demonstrations from ROS bag files.
    Assumes bags have been preprocessed into pickle files.
    """
    
    def __init__(
        self,
        data_dir: str,
        transform=None,
        temporal_context: int = 1,
        subsample_factor: int = 1
    ):
        """
        Initialize RosbagDataset.
        
        Args:
            data_dir: Directory containing preprocessed bag data
            transform: Optional transform to apply to observations
            temporal_context: Number of past frames to include
            subsample_factor: Use every Nth sample
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.temporal_context = temporal_context
        self.subsample_factor = subsample_factor
        
        # Load preprocessed data
        self.episodes = []
        self._load_episodes()
        
        # Build index for fast access
        self.samples = []
        self._build_sample_index()
        
    def _load_episodes(self) -> None:
        """Load all preprocessed episode files."""
        episode_files = sorted(self.data_dir.glob("episode_*.pkl"))
        
        for episode_file in episode_files:
            with open(episode_file, 'rb') as f:
                episode_data = pickle.load(f)
                self.episodes.append(episode_data)
        
        if not self.episodes:
            raise ValueError(f"No episode files found in {self.data_dir}")
        
        print(f"Loaded {len(self.episodes)} episodes from {self.data_dir}")
    
    def _build_sample_index(self) -> None:
        """Build index mapping dataset index to (episode, timestep)."""
        for ep_idx, episode in enumerate(self.episodes):
            num_timesteps = len(episode['actions'])
            
            # Apply temporal context and subsampling
            start_idx = self.temporal_context - 1
            for t in range(start_idx, num_timesteps, self.subsample_factor):
                self.samples.append((ep_idx, t))
        
        print(f"Dataset contains {len(self.samples)} samples")
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing observations and actions
        """
        ep_idx, timestep = self.samples[idx]
        episode = self.episodes[ep_idx]
        
        # Get temporal context
        start_t = max(0, timestep - self.temporal_context + 1)
        context_indices = list(range(start_t, timestep + 1))
        
        # Pad if necessary
        while len(context_indices) < self.temporal_context:
            context_indices.insert(0, context_indices[0])
        
        # Load observations
        images = []
        lidar_points = []
        states = []
        
        for t in context_indices:
            # RGB image
            if 'images' in episode:
                img_data = episode['images'][t]
                if isinstance(img_data, bytes):
                    img = Image.open(io.BytesIO(img_data))
                else:
                    img = Image.fromarray(img_data)
                
                if self.transform:
                    img = self.transform(img)
                images.append(img)
            
            # LiDAR
            if 'lidar' in episode:
                lidar = episode['lidar'][t]
                if not isinstance(lidar, np.ndarray):
                    lidar = np.array(lidar)
                lidar_points.append(torch.from_numpy(lidar).float())
            
            # State
            if 'states' in episode:
                state = episode['states'][t]
                if not isinstance(state, np.ndarray):
                    state = np.array(state)
                states.append(torch.from_numpy(state).float())
        
        # Get action
        action = episode['actions'][timestep]
        if not isinstance(action, np.ndarray):
            action = np.array(action)
        action = torch.from_numpy(action).float()
        
        # Prepare output
        output = {'action': action}
        
        if images:
            output['image'] = torch.stack(images) if self.temporal_context > 1 else images[0]
        
        if lidar_points:
            output['lidar'] = torch.stack(lidar_points) if self.temporal_context > 1 else lidar_points[0]
        
        if states:
            output['state'] = torch.stack(states) if self.temporal_context > 1 else states[0]
        
        # Add metadata
        output['episode_id'] = ep_idx
        output['timestep'] = timestep
        
        return output
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Compute dataset statistics for normalization.
        
        Returns:
            Dictionary containing statistics
        """
        all_actions = []
        all_states = []
        
        for episode in self.episodes:
            all_actions.extend(episode['actions'])
            if 'states' in episode:
                all_states.extend(episode['states'])
        
        all_actions = np.array(all_actions)
        stats = {
            'action_mean': np.mean(all_actions, axis=0),
            'action_std': np.std(all_actions, axis=0),
            'action_min': np.min(all_actions, axis=0),
            'action_max': np.max(all_actions, axis=0)
        }
        
        if all_states:
            all_states = np.array(all_states)
            stats['state_mean'] = np.mean(all_states, axis=0)
            stats['state_std'] = np.std(all_states, axis=0)
            stats['state_min'] = np.min(all_states, axis=0)
            stats['state_max'] = np.max(all_states, axis=0)
        
        return stats


def preprocess_rosbag(
    bag_file: str,
    output_dir: str,
    topics: Dict[str, str],
    episode_id: int
) -> None:
    """
    Preprocess a ROS bag file into a pickle file for fast loading.
    
    Args:
        bag_file: Path to ROS bag file
        output_dir: Output directory for preprocessed data
        topics: Dictionary mapping data types to topic names
        episode_id: Episode ID number
    """
    try:
        import rosbag
        from sensor_msgs.msg import Image, PointCloud2
        from cv_bridge import CvBridge
        import sensor_msgs.point_cloud2 as pc2
    except ImportError:
        raise ImportError("ROS not available. Please install ROS and rosbag_python.")
    
    bridge = CvBridge()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    episode_data = {
        'images': [],
        'lidar': [],
        'states': [],
        'actions': []
    }
    
    # Read bag file
    bag = rosbag.Bag(bag_file, 'r')
    
    # Get all messages
    image_msgs = []
    lidar_msgs = []
    state_msgs = []
    action_msgs = []
    
    for topic, msg, t in bag.read_messages():
        if topic == topics.get('camera'):
            image_msgs.append((t.to_sec(), msg))
        elif topic == topics.get('lidar'):
            lidar_msgs.append((t.to_sec(), msg))
        elif topic == topics.get('state'):
            state_msgs.append((t.to_sec(), msg))
        elif topic == topics.get('action'):
            action_msgs.append((t.to_sec(), msg))
    
    bag.close()
    
    # Synchronize messages by timestamp
    # Use actions as reference
    for action_time, action_msg in action_msgs:
        # Extract action
        action = np.array([action_msg.drive.steering_angle, action_msg.drive.speed])
        episode_data['actions'].append(action)
        
        # Find closest image
        if image_msgs:
            closest_img = min(image_msgs, key=lambda x: abs(x[0] - action_time))
            img = bridge.imgmsg_to_cv2(closest_img[1], desired_encoding='rgb8')
            episode_data['images'].append(img)
        
        # Find closest LiDAR
        if lidar_msgs:
            closest_lidar = min(lidar_msgs, key=lambda x: abs(x[0] - action_time))
            points = list(pc2.read_points(closest_lidar[1], skip_nans=True))
            points_array = np.array(points, dtype=np.float32)
            episode_data['lidar'].append(points_array)
        
        # Find closest state
        if state_msgs:
            closest_state = min(state_msgs, key=lambda x: abs(x[0] - action_time))
            state = extract_state_from_msg(closest_state[1])
            episode_data['states'].append(state)
    
    # Save preprocessed episode
    output_file = output_dir / f"episode_{episode_id:04d}.pkl"
    with open(output_file, 'wb') as f:
        pickle.dump(episode_data, f)
    
    print(f"Preprocessed episode {episode_id} saved to {output_file}")
    print(f"  - {len(episode_data['actions'])} timesteps")


def extract_state_from_msg(state_msg) -> np.ndarray:
    """
    Extract state vector from ROS message.
    
    Args:
        state_msg: ROS state message
        
    Returns:
        State vector as numpy array
    """
    # This depends on your specific message type
    # Example for a custom VehicleState message
    state = np.array([
        state_msg.velocity.linear.x,
        state_msg.velocity.angular.z,
        state_msg.acceleration.linear.x,
        state_msg.acceleration.linear.y,
        state_msg.steering_angle,
        state_msg.pose.position.x,
        state_msg.pose.position.y,
        state_msg.pose.orientation.z  # yaw
    ], dtype=np.float32)
    
    return state
