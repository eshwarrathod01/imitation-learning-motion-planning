"""
Expert controller for generating demonstrations.
Rule-based controller that follows lanes, avoids obstacles, and respects traffic rules.
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class Waypoint:
    """Waypoint for path following."""
    x: float
    y: float
    heading: float
    speed_limit: float


class ExpertController:
    """Rule-based expert controller for autonomous driving."""
    
    def __init__(self, config: dict):
        """
        Initialize expert controller.
        
        Args:
            config: Controller configuration
        """
        self.config = config
        
        # Control gains
        self.lateral_kp = 2.0
        self.lateral_kd = 0.5
        self.speed_kp = 0.5
        self.speed_ki = 0.1
        
        # Safety parameters
        self.min_obstacle_distance = 3.0  # meters
        self.emergency_brake_distance = 2.0  # meters
        self.comfortable_deceleration = -2.0  # m/s²
        
        # State
        self.prev_lateral_error = 0.0
        self.speed_error_integral = 0.0
        
        # Path following
        self.waypoints: List[Waypoint] = []
        self.current_waypoint_idx = 0
    
    def set_waypoints(self, waypoints: List[Waypoint]) -> None:
        """
        Set waypoints for path following.
        
        Args:
            waypoints: List of waypoints to follow
        """
        self.waypoints = waypoints
        self.current_waypoint_idx = 0
    
    def get_action(self, observation: Dict) -> np.ndarray:
        """
        Compute expert action from observation.
        
        Args:
            observation: Dictionary containing sensor data and state
                - 'position': (x, y) position
                - 'heading': current heading (radians)
                - 'speed': current speed (m/s)
                - 'obstacles': list of obstacle positions
                - 'traffic_light': traffic light state
                - 'lane_center': center of current lane
                
        Returns:
            Action array [steering_angle, throttle/brake]
        """
        # Extract state
        position = observation.get('position', (0, 0))
        heading = observation.get('heading', 0)
        speed = observation.get('speed', 0)
        obstacles = observation.get('obstacles', [])
        traffic_light = observation.get('traffic_light', 'green')
        
        # Update waypoint
        if self.waypoints:
            self._update_current_waypoint(position)
        
        # Compute lateral control (steering)
        steering = self._compute_steering(position, heading, speed)
        
        # Compute longitudinal control (throttle/brake)
        throttle = self._compute_throttle(
            speed,
            obstacles,
            traffic_light
        )
        
        # Ensure smooth control
        steering = np.clip(steering, -1.0, 1.0)
        throttle = np.clip(throttle, -1.0, 1.0)
        
        return np.array([steering, throttle], dtype=np.float32)
    
    def _update_current_waypoint(self, position: Tuple[float, float]) -> None:
        """Update current waypoint based on position."""
        if self.current_waypoint_idx >= len(self.waypoints):
            return
        
        current_wp = self.waypoints[self.current_waypoint_idx]
        
        # Check if close enough to advance to next waypoint
        distance = np.sqrt(
            (position[0] - current_wp.x)**2 +
            (position[1] - current_wp.y)**2
        )
        
        if distance < 2.0 and self.current_waypoint_idx < len(self.waypoints) - 1:
            self.current_waypoint_idx += 1
    
    def _compute_steering(
        self,
        position: Tuple[float, float],
        heading: float,
        speed: float
    ) -> float:
        """
        Compute steering angle using pure pursuit or PD controller.
        
        Args:
            position: Current position
            heading: Current heading
            speed: Current speed
            
        Returns:
            Steering angle (normalized to [-1, 1])
        """
        if not self.waypoints or self.current_waypoint_idx >= len(self.waypoints):
            return 0.0
        
        # Get target waypoint
        target_wp = self.waypoints[self.current_waypoint_idx]
        
        # Compute lateral error (cross-track error)
        dx = target_wp.x - position[0]
        dy = target_wp.y - position[1]
        
        # Transform to vehicle frame
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        
        lateral_error = -sin_h * dx + cos_h * dy
        
        # Compute heading error
        target_heading = target_wp.heading
        heading_error = self._normalize_angle(target_heading - heading)
        
        # PD control
        lateral_error_rate = lateral_error - self.prev_lateral_error
        self.prev_lateral_error = lateral_error
        
        steering_command = (
            self.lateral_kp * (lateral_error + heading_error) +
            self.lateral_kd * lateral_error_rate
        )
        
        # Normalize to [-1, 1]
        max_steering_angle = 0.5  # radians
        steering_normalized = steering_command / max_steering_angle
        
        return float(steering_normalized)
    
    def _compute_throttle(
        self,
        current_speed: float,
        obstacles: List[Tuple[float, float]],
        traffic_light: str
    ) -> float:
        """
        Compute throttle/brake command.
        
        Args:
            current_speed: Current speed (m/s)
            obstacles: List of obstacle positions
            traffic_light: Traffic light state
            
        Returns:
            Throttle command (normalized to [-1, 1])
        """
        # Get target speed
        if self.waypoints and self.current_waypoint_idx < len(self.waypoints):
            target_speed = self.waypoints[self.current_waypoint_idx].speed_limit
        else:
            target_speed = 10.0  # default
        
        # Check for obstacles
        min_obstacle_dist = self._get_min_obstacle_distance(obstacles)
        
        # Emergency brake if obstacle too close
        if min_obstacle_dist < self.emergency_brake_distance:
            return -1.0  # full brake
        
        # Slow down for obstacles
        if min_obstacle_dist < self.min_obstacle_distance:
            target_speed = min(
                target_speed,
                current_speed * 0.5
            )
        
        # Stop for red light
        if traffic_light == 'red':
            target_speed = 0.0
        elif traffic_light == 'yellow':
            target_speed = min(target_speed, current_speed * 0.7)
        
        # PI control for speed
        speed_error = target_speed - current_speed
        self.speed_error_integral += speed_error
        self.speed_error_integral = np.clip(self.speed_error_integral, -10, 10)
        
        throttle_command = (
            self.speed_kp * speed_error +
            self.speed_ki * self.speed_error_integral
        )
        
        return float(throttle_command)
    
    def _get_min_obstacle_distance(
        self,
        obstacles: List[Tuple[float, float]]
    ) -> float:
        """
        Get distance to closest obstacle.
        
        Args:
            obstacles: List of obstacle positions
            
        Returns:
            Distance to closest obstacle (inf if no obstacles)
        """
        if not obstacles:
            return float('inf')
        
        distances = [
            np.sqrt(obs[0]**2 + obs[1]**2)
            for obs in obstacles
        ]
        
        return min(distances)
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def reset(self) -> None:
        """Reset controller state."""
        self.prev_lateral_error = 0.0
        self.speed_error_integral = 0.0
        self.current_waypoint_idx = 0
