"""
Safety-critical evaluation metrics for autonomous driving.
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field


@dataclass
class EpisodeMetrics:
    """Container for episode-level metrics."""
    
    # Success metrics
    goal_reached: bool = False
    timeout: bool = False
    
    # Collision metrics
    num_collisions: int = 0
    collision_with_vehicle: int = 0
    collision_with_pedestrian: int = 0
    collision_with_static: int = 0
    collision_with_boundary: int = 0
    
    # Rule violations
    num_red_light_violations: int = 0
    num_stop_sign_violations: int = 0
    num_speed_violations: int = 0
    num_lane_departures: int = 0
    num_wrong_way: int = 0
    num_crosswalk_violations: int = 0
    
    # Comfort metrics
    max_longitudinal_jerk: float = 0.0
    max_lateral_jerk: float = 0.0
    mean_longitudinal_jerk: float = 0.0
    mean_lateral_jerk: float = 0.0
    max_longitudinal_accel: float = 0.0
    max_lateral_accel: float = 0.0
    mean_longitudinal_accel: float = 0.0
    mean_lateral_accel: float = 0.0
    max_steering_rate: float = 0.0
    mean_steering_rate: float = 0.0
    
    # Efficiency metrics
    episode_length: int = 0
    time_to_goal: float = 0.0
    path_length: float = 0.0
    mean_speed: float = 0.0
    
    # Progress metrics
    distance_to_goal: float = 0.0
    waypoints_completed: int = 0
    progress_ratio: float = 0.0
    
    # Trajectory data for analysis
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    velocities: List[float] = field(default_factory=list)
    accelerations: List[float] = field(default_factory=list)
    jerks: List[float] = field(default_factory=list)
    steering_angles: List[float] = field(default_factory=list)


class MetricsComputer:
    """Compute safety-critical metrics from episode data."""
    
    def __init__(self, config: dict):
        """
        Initialize metrics computer.
        
        Args:
            config: Metrics configuration
        """
        self.config = config
        
        # Thresholds
        collision_config = config.get('collision', {})
        self.collision_distance_threshold = collision_config.get(
            'distance_threshold', 0.3
        )
        
        success_config = config.get('success', {})
        self.goal_distance_threshold = success_config.get(
            'goal_distance_threshold', 2.0
        )
        
        rule_config = config.get('rule_violations', {})
        self.speed_limit_threshold = 1.5  # m/s over limit
        self.lane_departure_threshold = 0.5  # meters from center
        
        comfort_config = config.get('comfort', {})
        jerk_config = comfort_config.get('jerk', {})
        self.longitudinal_jerk_threshold = jerk_config.get('longitudinal_threshold', 10.0)
        self.lateral_jerk_threshold = jerk_config.get('lateral_threshold', 10.0)
    
    def compute_episode_metrics(
        self,
        episode_data: Dict
    ) -> EpisodeMetrics:
        """
        Compute all metrics for an episode.
        
        Args:
            episode_data: Dictionary containing episode trajectory data
            
        Returns:
            EpisodeMetrics object
        """
        metrics = EpisodeMetrics()
        
        # Extract data
        positions = episode_data.get('positions', [])
        velocities = episode_data.get('velocities', [])
        accelerations = episode_data.get('accelerations', [])
        steering_angles = episode_data.get('steering_angles', [])
        collisions = episode_data.get('collisions', [])
        violations = episode_data.get('violations', [])
        
        # Compute success metrics
        metrics.goal_reached = episode_data.get('goal_reached', False)
        metrics.timeout = episode_data.get('timeout', False)
        metrics.distance_to_goal = episode_data.get('final_distance_to_goal', 0.0)
        
        # Compute collision metrics
        metrics.num_collisions = len(collisions)
        for collision in collisions:
            collision_type = collision.get('type', 'unknown')
            if collision_type == 'vehicle':
                metrics.collision_with_vehicle += 1
            elif collision_type == 'pedestrian':
                metrics.collision_with_pedestrian += 1
            elif collision_type == 'static':
                metrics.collision_with_static += 1
            elif collision_type == 'boundary':
                metrics.collision_with_boundary += 1
        
        # Compute rule violations
        for violation in violations:
            violation_type = violation.get('type', 'unknown')
            if violation_type == 'red_light':
                metrics.num_red_light_violations += 1
            elif violation_type == 'stop_sign':
                metrics.num_stop_sign_violations += 1
            elif violation_type == 'speed_limit':
                metrics.num_speed_violations += 1
            elif violation_type == 'lane_departure':
                metrics.num_lane_departures += 1
            elif violation_type == 'wrong_way':
                metrics.num_wrong_way += 1
            elif violation_type == 'crosswalk':
                metrics.num_crosswalk_violations += 1
        
        # Compute comfort metrics
        if len(accelerations) > 0:
            accel_array = np.array(accelerations)
            metrics.max_longitudinal_accel = float(np.max(np.abs(accel_array)))
            metrics.mean_longitudinal_accel = float(np.mean(np.abs(accel_array)))
            
            # Compute jerk (derivative of acceleration)
            if len(accel_array) > 1:
                jerks = np.diff(accel_array, axis=0)
                metrics.max_longitudinal_jerk = float(np.max(np.abs(jerks)))
                metrics.mean_longitudinal_jerk = float(np.mean(np.abs(jerks)))
                metrics.jerks = jerks.tolist()
        
        if len(steering_angles) > 1:
            steering_array = np.array(steering_angles)
            steering_rates = np.diff(steering_array)
            metrics.max_steering_rate = float(np.max(np.abs(steering_rates)))
            metrics.mean_steering_rate = float(np.mean(np.abs(steering_rates)))
        
        # Compute efficiency metrics
        metrics.episode_length = len(positions)
        metrics.time_to_goal = episode_data.get('episode_time', 0.0)
        
        if len(positions) > 1:
            path_length = 0.0
            for i in range(1, len(positions)):
                dx = positions[i][0] - positions[i-1][0]
                dy = positions[i][1] - positions[i-1][1]
                path_length += np.sqrt(dx**2 + dy**2)
            metrics.path_length = path_length
        
        if len(velocities) > 0:
            metrics.mean_speed = float(np.mean(velocities))
        
        # Progress metrics
        metrics.waypoints_completed = episode_data.get('waypoints_completed', 0)
        total_waypoints = episode_data.get('total_waypoints', 1)
        metrics.progress_ratio = metrics.waypoints_completed / max(total_waypoints, 1)
        
        # Store trajectory data
        metrics.trajectory = positions
        metrics.velocities = velocities
        metrics.accelerations = accelerations
        metrics.steering_angles = steering_angles
        
        return metrics
    
    def aggregate_metrics(
        self,
        episode_metrics_list: List[EpisodeMetrics]
    ) -> Dict[str, float]:
        """
        Aggregate metrics across multiple episodes.
        
        Args:
            episode_metrics_list: List of episode metrics
            
        Returns:
            Dictionary of aggregated metrics
        """
        if not episode_metrics_list:
            return {}
        
        n_episodes = len(episode_metrics_list)
        
        # Success metrics
        success_rate = sum(
            m.goal_reached for m in episode_metrics_list
        ) / n_episodes
        timeout_rate = sum(
            m.timeout for m in episode_metrics_list
        ) / n_episodes
        
        # Collision metrics
        collision_rate = sum(
            m.num_collisions > 0 for m in episode_metrics_list
        ) / n_episodes
        mean_collisions_per_episode = np.mean([
            m.num_collisions for m in episode_metrics_list
        ])
        
        # Rule violation metrics
        red_light_violation_rate = sum(
            m.num_red_light_violations > 0 for m in episode_metrics_list
        ) / n_episodes
        
        # Comfort metrics
        mean_max_jerk = np.mean([
            m.max_longitudinal_jerk for m in episode_metrics_list
        ])
        mean_avg_jerk = np.mean([
            m.mean_longitudinal_jerk for m in episode_metrics_list
        ])
        
        # Efficiency metrics
        mean_time_to_goal = np.mean([
            m.time_to_goal for m in episode_metrics_list if m.goal_reached
        ]) if any(m.goal_reached for m in episode_metrics_list) else 0.0
        
        mean_progress = np.mean([
            m.progress_ratio for m in episode_metrics_list
        ])
        
        aggregated = {
            'success_rate': success_rate,
            'timeout_rate': timeout_rate,
            'collision_rate': collision_rate,
            'mean_collisions_per_episode': mean_collisions_per_episode,
            'red_light_violation_rate': red_light_violation_rate,
            'mean_max_longitudinal_jerk': mean_max_jerk,
            'mean_avg_longitudinal_jerk': mean_avg_jerk,
            'mean_time_to_goal': mean_time_to_goal,
            'mean_progress_ratio': mean_progress,
            'num_episodes': n_episodes
        }
        
        return aggregated
