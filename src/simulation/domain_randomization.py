"""
Domain randomization for simulation robustness.
"""

import numpy as np
from typing import Dict, Any


class DomainRandomizer:
    """Apply domain randomization to simulation environment."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize domain randomizer.
        
        Args:
            config: Randomization configuration
        """
        self.config = config
        self.enabled = config.get('enabled', True)
    
    def randomize_lighting(self) -> Dict[str, float]:
        """
        Randomize lighting conditions.
        
        Returns:
            Dictionary of lighting parameters
        """
        if not self.enabled:
            return {'brightness': 1.0, 'contrast': 1.0}
        
        lighting_range = self.config.get('lighting', [0.7, 1.3])
        
        return {
            'brightness': np.random.uniform(*lighting_range),
            'contrast': np.random.uniform(0.8, 1.2),
            'ambient': np.random.uniform(0.3, 0.7)
        }
    
    def randomize_weather(self) -> Dict[str, Any]:
        """
        Randomize weather conditions.
        
        Returns:
            Dictionary of weather parameters
        """
        if not self.enabled:
            return {'condition': 'clear', 'intensity': 0.0}
        
        weather_options = self.config.get('weather', ['clear'])
        condition = np.random.choice(weather_options)
        
        # Intensity depends on condition
        if condition in ['rain', 'snow', 'fog']:
            intensity = np.random.uniform(0.3, 0.9)
        else:
            intensity = 0.0
        
        return {
            'condition': condition,
            'intensity': intensity,
            'wind_speed': np.random.uniform(*self.config.get('wind', [0, 5]))
        }
    
    def randomize_vehicle_dynamics(self) -> Dict[str, float]:
        """
        Randomize vehicle dynamics parameters.
        
        Returns:
            Dictionary of dynamics parameters
        """
        if not self.enabled:
            return {'mass': 1.0, 'friction': 1.0, 'drag': 1.0}
        
        return {
            'mass': np.random.uniform(0.9, 1.1),
            'friction': np.random.uniform(*self.config.get('friction', [0.8, 1.2])),
            'drag': np.random.uniform(0.9, 1.1),
            'tire_stiffness': np.random.uniform(0.85, 1.15)
        }
    
    def randomize_sensor_noise(self) -> Dict[str, float]:
        """
        Randomize sensor noise parameters.
        
        Returns:
            Dictionary of noise parameters
        """
        if not self.enabled:
            return {
                'camera_noise': 0.0,
                'lidar_noise': 0.0,
                'position_noise': 0.0
            }
        
        return {
            'camera_noise': np.random.uniform(0.0, 0.02),
            'lidar_noise': np.random.uniform(0.0, 0.05),
            'position_noise': np.random.uniform(0.0, 0.1),
            'velocity_noise': np.random.uniform(0.0, 0.1)
        }
    
    def randomize_obstacles(self, base_count: int) -> Dict[str, Any]:
        """
        Randomize obstacle placement and count.
        
        Args:
            base_count: Base number of obstacles
            
        Returns:
            Dictionary of obstacle parameters
        """
        if not self.enabled:
            return {'count': base_count, 'positions': []}
        
        # Vary obstacle count
        count_variation = np.random.randint(-2, 3)
        count = max(0, base_count + count_variation)
        
        # Generate random positions (would be constrained by scenario)
        positions = []
        for _ in range(count):
            x = np.random.uniform(-50, 50)
            y = np.random.uniform(-50, 50)
            positions.append((x, y))
        
        return {
            'count': count,
            'positions': positions,
            'sizes': [np.random.uniform(0.5, 2.0) for _ in range(count)]
        }
    
    def randomize_traffic(self, base_density: float) -> Dict[str, Any]:
        """
        Randomize traffic density and behavior.
        
        Args:
            base_density: Base traffic density
            
        Returns:
            Dictionary of traffic parameters
        """
        if not self.enabled:
            return {'density': base_density, 'aggressiveness': 0.5}
        
        density = base_density * np.random.uniform(0.7, 1.3)
        
        return {
            'density': np.clip(density, 0.0, 1.0),
            'aggressiveness': np.random.uniform(0.3, 0.8),
            'vehicle_speed_variation': np.random.uniform(0.8, 1.2)
        }
    
    def get_full_randomization(
        self,
        base_scenario: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Apply full domain randomization to scenario.
        
        Args:
            base_scenario: Base scenario configuration
            
        Returns:
            Randomized scenario configuration
        """
        randomized = base_scenario.copy()
        
        randomized['lighting'] = self.randomize_lighting()
        randomized['weather'] = self.randomize_weather()
        randomized['dynamics'] = self.randomize_vehicle_dynamics()
        randomized['sensor_noise'] = self.randomize_sensor_noise()
        randomized['obstacles'] = self.randomize_obstacles(
            base_scenario.get('static_obstacles', 0)
        )
        randomized['traffic'] = self.randomize_traffic(
            base_scenario.get('traffic_density', 0.3)
        )
        
        return randomized
