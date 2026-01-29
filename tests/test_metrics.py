"""
Unit tests for evaluation metrics.
"""

import pytest
import numpy as np
from src.evaluation.metrics import MetricsComputer, EpisodeMetrics
from src.evaluation.comfort import ComfortEvaluator


def test_episode_metrics_creation():
    """Test creating episode metrics."""
    metrics = EpisodeMetrics()
    assert metrics.goal_reached == False
    assert metrics.num_collisions == 0
    assert len(metrics.trajectory) == 0


def test_metrics_computer_success():
    """Test success metrics computation."""
    config = {
        'collision': {'distance_threshold': 0.3},
        'success': {'goal_distance_threshold': 2.0}
    }
    computer = MetricsComputer(config)
    
    episode_data = {
        'positions': [(0, 0), (10, 0), (20, 0)],
        'velocities': [5.0, 5.0, 0.0],
        'accelerations': [0.5, 0.0, -2.0],
        'steering_angles': [0.0, 0.1, 0.0],
        'collisions': [],
        'violations': [],
        'goal_reached': True,
        'timeout': False,
        'episode_time': 10.0,
        'waypoints_completed': 5,
        'total_waypoints': 5,
        'final_distance_to_goal': 0.5
    }
    
    metrics = computer.compute_episode_metrics(episode_data)
    
    assert metrics.goal_reached == True
    assert metrics.num_collisions == 0
    assert metrics.episode_length == 3
    assert metrics.waypoints_completed == 5


def test_metrics_computer_collisions():
    """Test collision metrics."""
    config = {'collision': {}, 'success': {}, 'rule_violations': {}}
    computer = MetricsComputer(config)
    
    episode_data = {
        'positions': [(0, 0)],
        'velocities': [0.0],
        'accelerations': [0.0],
        'steering_angles': [0.0],
        'collisions': [
            {'type': 'vehicle', 'timestep': 5},
            {'type': 'pedestrian', 'timestep': 10}
        ],
        'violations': [],
        'goal_reached': False,
        'timeout': False,
        'episode_time': 5.0,
        'waypoints_completed': 0,
        'total_waypoints': 10
    }
    
    metrics = computer.compute_episode_metrics(episode_data)
    
    assert metrics.num_collisions == 2
    assert metrics.collision_with_vehicle == 1
    assert metrics.collision_with_pedestrian == 1


def test_aggregate_metrics():
    """Test aggregation across episodes."""
    config = {'collision': {}, 'success': {}, 'comfort': {}}
    computer = MetricsComputer(config)
    
    episodes = [
        EpisodeMetrics(goal_reached=True, num_collisions=0),
        EpisodeMetrics(goal_reached=True, num_collisions=0),
        EpisodeMetrics(goal_reached=False, num_collisions=1),
    ]
    
    aggregated = computer.aggregate_metrics(episodes)
    
    assert aggregated['success_rate'] == pytest.approx(2/3)
    assert aggregated['collision_rate'] == pytest.approx(1/3)
    assert aggregated['num_episodes'] == 3


def test_comfort_jerk_computation():
    """Test jerk computation."""
    config = {'jerk': {'longitudinal_threshold': 10.0}}
    evaluator = ComfortEvaluator(config)
    
    accelerations = [0.0, 1.0, 2.0, 2.5, 2.0, 1.0]
    dt = 0.1
    
    jerk_metrics = evaluator.compute_jerk(accelerations, dt)
    
    assert 'max_jerk' in jerk_metrics
    assert 'mean_jerk' in jerk_metrics
    assert jerk_metrics['max_jerk'] >= 0


def test_comfort_acceleration_metrics():
    """Test acceleration metrics."""
    config = {
        'acceleration': {
            'longitudinal_max': 4.0,
            'longitudinal_min': -5.0,
            'lateral_max': 3.0
        }
    }
    evaluator = ComfortEvaluator(config)
    
    accelerations = [
        (2.0, 0.5),
        (3.0, 1.0),
        (-2.0, -0.5),
        (1.0, 0.2)
    ]
    
    metrics = evaluator.compute_acceleration_metrics(accelerations)
    
    assert 'max_longitudinal_accel' in metrics
    assert 'max_lateral_accel' in metrics
    assert 'harsh_braking_count' in metrics


def test_comfort_overall_score():
    """Test overall comfort score computation."""
    config = {
        'jerk': {'longitudinal_threshold': 10.0},
        'acceleration': {
            'longitudinal_max': 4.0,
            'lateral_max': 3.0
        },
        'steering': {'max_rate': 0.3}
    }
    evaluator = ComfortEvaluator(config)
    
    jerk_metrics = {'max_jerk': 5.0}
    accel_metrics = {
        'max_longitudinal_accel': 3.0,
        'max_lateral_accel': 2.0
    }
    steering_metrics = {'max_steering_rate': 0.2, 'smoothness_score': 0.8}
    
    score = evaluator.compute_overall_comfort_score(
        jerk_metrics,
        accel_metrics,
        steering_metrics
    )
    
    assert 0 <= score <= 100


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
