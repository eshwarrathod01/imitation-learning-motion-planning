"""
Scenario manager for simulation environments.
Handles scenario generation, loading, and randomization.
"""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Scenario:
    """Scenario configuration."""
    name: str
    world: str
    start_position: tuple
    goal_position: tuple
    waypoints: List[tuple]
    traffic_density: float
    static_obstacles: int
    dynamic_obstacles: int
    weather: str
    time_of_day: str
    traffic_lights: List[Dict]
    speed_limits: Dict[str, float]


class ScenarioManager:
    """Manage simulation scenarios for training and evaluation."""
    
    def __init__(self, config: dict):
        """
        Initialize scenario manager.
        
        Args:
            config: Scenario configuration
        """
        self.config = config
        self.curriculum_stages = config.get('curriculum', {}).get('stages', [])
        self.current_stage = 0
        
        # Domain randomization settings
        self.randomization_config = config.get('domain_randomization', {})
    
    def get_stage_scenarios(self, stage_idx: int) -> List[Scenario]:
        """
        Get scenarios for a curriculum stage.
        
        Args:
            stage_idx: Stage index
            
        Returns:
            List of scenarios for the stage
        """
        if stage_idx >= len(self.curriculum_stages):
            raise ValueError(f"Invalid stage index: {stage_idx}")
        
        stage_config = self.curriculum_stages[stage_idx]
        scenarios = []
        
        for scenario_config in stage_config.get('scenarios', []):
            scenario = self._create_scenario(scenario_config, stage_config)
            scenarios.append(scenario)
        
        return scenarios
    
    def _create_scenario(
        self,
        scenario_config: Dict,
        stage_config: Dict
    ) -> Scenario:
        """
        Create a scenario from configuration.
        
        Args:
            scenario_config: Scenario-specific config
            stage_config: Stage-level config
            
        Returns:
            Scenario object
        """
        # Extract scenario parameters
        scenario_type = scenario_config.get('type', 'straight_road')
        
        # Generate waypoints based on scenario type
        waypoints = self._generate_waypoints(scenario_type, scenario_config)
        
        # Set start and goal
        if waypoints:
            start_position = (waypoints[0][0], waypoints[0][1])
            goal_position = (waypoints[-1][0], waypoints[-1][1])
        else:
            start_position = (0, 0)
            goal_position = (100, 0)
        
        scenario = Scenario(
            name=f"{stage_config['name']}_{scenario_type}",
            world=stage_config.get('world', 'default'),
            start_position=start_position,
            goal_position=goal_position,
            waypoints=waypoints,
            traffic_density=scenario_config.get('traffic_density', 0.0),
            static_obstacles=scenario_config.get('static_obstacles', 0),
            dynamic_obstacles=scenario_config.get('dynamic_obstacles', 0),
            weather=scenario_config.get('weather', 'clear'),
            time_of_day=scenario_config.get('time_of_day', 'day'),
            traffic_lights=[],
            speed_limits={'default': 15.0}  # m/s
        )
        
        return scenario
    
    def _generate_waypoints(
        self,
        scenario_type: str,
        config: Dict
    ) -> List[tuple]:
        """
        Generate waypoints for scenario type.
        
        Args:
            scenario_type: Type of scenario
            config: Scenario configuration
            
        Returns:
            List of (x, y, heading) waypoints
        """
        waypoints = []
        
        if scenario_type == 'straight_road':
            length = config.get('length', 200)
            num_points = 20
            for i in range(num_points):
                x = i * length / num_points
                y = 0
                heading = 0
                waypoints.append((x, y, heading))
        
        elif scenario_type == 'four_way_intersection':
            # Approach intersection, turn, exit
            waypoints = [
                (0, 0, 0),
                (30, 0, 0),
                (50, 0, 0),  # At intersection
                (60, 10, np.pi/4),  # Turning
                (70, 20, np.pi/2),  # After turn
                (70, 50, np.pi/2)  # Exited
            ]
        
        elif scenario_type == 't_intersection':
            waypoints = [
                (0, 0, 0),
                (40, 0, 0),
                (50, 5, np.pi/4),
                (55, 15, np.pi/2),
                (55, 40, np.pi/2)
            ]
        
        elif scenario_type == 'urban_street':
            # More complex urban path with multiple turns
            waypoints = [
                (0, 0, 0),
                (50, 0, 0),
                (60, 10, np.pi/4),
                (65, 20, np.pi/2),
                (65, 60, np.pi/2),
                (75, 70, np.pi/4),
                (90, 75, 0),
                (120, 75, 0)
            ]
        
        elif scenario_type == 'roundabout':
            # Circular path
            center_x, center_y = 50, 50
            radius = 20
            num_points = 16
            
            for i in range(num_points):
                angle = 2 * np.pi * i / num_points
                x = center_x + radius * np.cos(angle)
                y = center_y + radius * np.sin(angle)
                heading = angle + np.pi/2
                waypoints.append((x, y, heading))
        
        else:
            # Default: straight line
            waypoints = [(i * 10, 0, 0) for i in range(20)]
        
        return waypoints
    
    def apply_domain_randomization(self, scenario: Scenario) -> Scenario:
        """
        Apply domain randomization to scenario.
        
        Args:
            scenario: Base scenario
            
        Returns:
            Randomized scenario
        """
        if not self.randomization_config:
            return scenario
        
        # Randomize weather
        if 'weather' in self.randomization_config:
            weather_options = self.randomization_config['weather']
            scenario.weather = np.random.choice(weather_options)
        
        # Randomize time of day
        if 'time_of_day' in self.randomization_config:
            time_options = self.randomization_config['time_of_day']
            scenario.time_of_day = np.random.choice(time_options)
        
        # Randomize traffic density
        if 'traffic_density' in self.randomization_config:
            density_range = self.randomization_config['traffic_density']
            scenario.traffic_density *= np.random.uniform(*density_range)
        
        return scenario
    
    def check_stage_completion(
        self,
        stage_idx: int,
        evaluation_results: Dict
    ) -> bool:
        """
        Check if curriculum stage is completed.
        
        Args:
            stage_idx: Stage index
            evaluation_results: Evaluation metrics
            
        Returns:
            True if stage is completed
        """
        if stage_idx >= len(self.curriculum_stages):
            return True
        
        stage_config = self.curriculum_stages[stage_idx]
        
        success_threshold = stage_config.get('success_threshold', 0.9)
        collision_threshold = stage_config.get('collision_threshold', 0.1)
        
        success_rate = evaluation_results.get('success_rate', 0.0)
        collision_rate = evaluation_results.get('collision_rate', 1.0)
        
        return (
            success_rate >= success_threshold and
            collision_rate <= collision_threshold
        )
    
    def advance_stage(self) -> bool:
        """
        Advance to next curriculum stage.
        
        Returns:
            True if advanced, False if already at last stage
        """
        if self.current_stage < len(self.curriculum_stages) - 1:
            self.current_stage += 1
            return True
        return False
