"""
Comfort metrics computation for autonomous driving.
Evaluates jerk, acceleration, and smoothness of driving.
"""

import numpy as np
from typing import List, Dict, Tuple


class ComfortEvaluator:
    """Evaluate driving comfort metrics."""
    
    def __init__(self, config: dict):
        """
        Initialize comfort evaluator.
        
        Args:
            config: Comfort configuration
        """
        self.config = config
        
        # Thresholds from config
        jerk_config = config.get('jerk', {})
        self.longitudinal_jerk_threshold = jerk_config.get('longitudinal_threshold', 10.0)
        self.lateral_jerk_threshold = jerk_config.get('lateral_threshold', 10.0)
        
        accel_config = config.get('acceleration', {})
        self.longitudinal_accel_max = accel_config.get('longitudinal_max', 4.0)
        self.longitudinal_accel_min = accel_config.get('longitudinal_min', -5.0)
        self.lateral_accel_max = accel_config.get('lateral_max', 3.0)
        
        steering_config = config.get('steering', {})
        self.max_steering_angle = steering_config.get('max_angle', 0.5)
        self.max_steering_rate = steering_config.get('max_rate', 0.3)
        self.smoothness_window = steering_config.get('smoothness_window', 10)
    
    def compute_jerk(
        self,
        accelerations: List[float],
        dt: float = 0.05
    ) -> Dict[str, float]:
        """
        Compute jerk metrics from acceleration trajectory.
        
        Args:
            accelerations: List of acceleration values
            dt: Time step (seconds)
            
        Returns:
            Dictionary of jerk metrics
        """
        if len(accelerations) < 2:
            return {
                'max_jerk': 0.0,
                'mean_jerk': 0.0,
                'rms_jerk': 0.0,
                'jerk_exceedance_rate': 0.0
            }
        
        accel_array = np.array(accelerations)
        
        # Compute jerk as derivative of acceleration
        jerks = np.diff(accel_array) / dt
        
        abs_jerks = np.abs(jerks)
        
        # Compute metrics
        max_jerk = float(np.max(abs_jerks))
        mean_jerk = float(np.mean(abs_jerks))
        rms_jerk = float(np.sqrt(np.mean(jerks**2)))
        
        # Percentage of time jerk exceeds threshold
        exceedances = np.sum(abs_jerks > self.longitudinal_jerk_threshold)
        jerk_exceedance_rate = exceedances / len(jerks) if len(jerks) > 0 else 0.0
        
        return {
            'max_jerk': max_jerk,
            'mean_jerk': mean_jerk,
            'rms_jerk': rms_jerk,
            'jerk_exceedance_rate': jerk_exceedance_rate
        }
    
    def compute_acceleration_metrics(
        self,
        accelerations: List[Tuple[float, float]]
    ) -> Dict[str, float]:
        """
        Compute acceleration comfort metrics.
        
        Args:
            accelerations: List of (longitudinal, lateral) acceleration tuples
            
        Returns:
            Dictionary of acceleration metrics
        """
        if not accelerations:
            return {
                'max_longitudinal_accel': 0.0,
                'max_lateral_accel': 0.0,
                'mean_longitudinal_accel': 0.0,
                'mean_lateral_accel': 0.0,
                'harsh_braking_count': 0,
                'harsh_acceleration_count': 0
            }
        
        accel_array = np.array(accelerations)
        
        longitudinal = accel_array[:, 0]
        lateral = accel_array[:, 1]
        
        # Max accelerations
        max_long_accel = float(np.max(np.abs(longitudinal)))
        max_lat_accel = float(np.max(np.abs(lateral)))
        
        # Mean accelerations
        mean_long_accel = float(np.mean(np.abs(longitudinal)))
        mean_lat_accel = float(np.mean(np.abs(lateral)))
        
        # Count harsh events
        harsh_braking = int(np.sum(longitudinal < self.longitudinal_accel_min))
        harsh_acceleration = int(np.sum(longitudinal > self.longitudinal_accel_max))
        
        return {
            'max_longitudinal_accel': max_long_accel,
            'max_lateral_accel': max_lat_accel,
            'mean_longitudinal_accel': mean_long_accel,
            'mean_lateral_accel': mean_lat_accel,
            'harsh_braking_count': harsh_braking,
            'harsh_acceleration_count': harsh_acceleration
        }
    
    def compute_steering_smoothness(
        self,
        steering_angles: List[float],
        dt: float = 0.05
    ) -> Dict[str, float]:
        """
        Compute steering smoothness metrics.
        
        Args:
            steering_angles: List of steering angles (radians)
            dt: Time step (seconds)
            
        Returns:
            Dictionary of steering metrics
        """
        if len(steering_angles) < 2:
            return {
                'max_steering_rate': 0.0,
                'mean_steering_rate': 0.0,
                'steering_reversals': 0,
                'smoothness_score': 1.0
            }
        
        steering_array = np.array(steering_angles)
        
        # Compute steering rate
        steering_rates = np.diff(steering_array) / dt
        abs_rates = np.abs(steering_rates)
        
        max_rate = float(np.max(abs_rates))
        mean_rate = float(np.mean(abs_rates))
        
        # Count steering reversals (sign changes)
        sign_changes = np.diff(np.sign(steering_rates))
        reversals = int(np.sum(np.abs(sign_changes) > 0))
        
        # Smoothness score: windowed variance of steering
        if len(steering_array) >= self.smoothness_window:
            windowed_variances = []
            for i in range(len(steering_array) - self.smoothness_window + 1):
                window = steering_array[i:i+self.smoothness_window]
                windowed_variances.append(np.var(window))
            
            # Normalize smoothness score (lower variance = higher score)
            mean_variance = np.mean(windowed_variances)
            smoothness_score = float(1.0 / (1.0 + mean_variance))
        else:
            smoothness_score = 1.0
        
        return {
            'max_steering_rate': max_rate,
            'mean_steering_rate': mean_rate,
            'steering_reversals': reversals,
            'smoothness_score': smoothness_score
        }
    
    def compute_overall_comfort_score(
        self,
        jerk_metrics: Dict[str, float],
        accel_metrics: Dict[str, float],
        steering_metrics: Dict[str, float]
    ) -> float:
        """
        Compute overall comfort score (0-100).
        
        Args:
            jerk_metrics: Jerk metrics
            accel_metrics: Acceleration metrics
            steering_metrics: Steering metrics
            
        Returns:
            Overall comfort score
        """
        # Penalize based on threshold exceedances
        jerk_penalty = min(1.0, jerk_metrics['max_jerk'] / self.longitudinal_jerk_threshold)
        
        accel_penalty = max(
            accel_metrics['max_longitudinal_accel'] / self.longitudinal_accel_max,
            accel_metrics['max_lateral_accel'] / self.lateral_accel_max
        )
        accel_penalty = min(1.0, accel_penalty)
        
        steering_penalty = min(1.0, steering_metrics['max_steering_rate'] / self.max_steering_rate)
        
        # Weighted combination
        comfort_score = 100.0 * (
            0.4 * (1.0 - jerk_penalty) +
            0.3 * (1.0 - accel_penalty) +
            0.3 * steering_metrics['smoothness_score']
        )
        
        return float(comfort_score)
