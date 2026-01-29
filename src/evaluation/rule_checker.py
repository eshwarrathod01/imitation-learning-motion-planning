"""
Traffic rule checker for autonomous driving evaluation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RuleViolation:
    """Container for a single rule violation."""
    type: str
    timestep: int
    position: Tuple[float, float]
    severity: str  # 'critical', 'major', 'minor'
    description: str


class RuleChecker:
    """Check traffic rule compliance during episodes."""
    
    def __init__(self, config: dict):
        """
        Initialize rule checker.
        
        Args:
            config: Rule checking configuration
        """
        self.config = config
        self.rules_config = config.get('rules', [])
        
        # Thresholds
        self.speed_limit_threshold = 1.5  # m/s over limit
        self.lane_departure_threshold = 0.5  # meters
        
        # Violation tracking
        self.violations: List[RuleViolation] = []
    
    def reset(self) -> None:
        """Reset violation tracking for new episode."""
        self.violations = []
    
    def check_red_light(
        self,
        position: Tuple[float, float],
        traffic_light_state: str,
        in_intersection: bool,
        timestep: int
    ) -> Optional[RuleViolation]:
        """
        Check for red light violation.
        
        Args:
            position: Current vehicle position
            traffic_light_state: State of traffic light ('red', 'yellow', 'green')
            in_intersection: Whether vehicle is in intersection
            timestep: Current timestep
            
        Returns:
            RuleViolation if violation occurred, None otherwise
        """
        if traffic_light_state == 'red' and in_intersection:
            violation = RuleViolation(
                type='red_light',
                timestep=timestep,
                position=position,
                severity='critical',
                description='Entered intersection on red light'
            )
            self.violations.append(violation)
            return violation
        
        return None
    
    def check_stop_sign(
        self,
        position: Tuple[float, float],
        near_stop_sign: bool,
        stopped: bool,
        timestep: int
    ) -> Optional[RuleViolation]:
        """
        Check for stop sign violation.
        
        Args:
            position: Current position
            near_stop_sign: Whether near stop sign
            stopped: Whether vehicle has stopped
            timestep: Current timestep
            
        Returns:
            RuleViolation if violation occurred
        """
        if near_stop_sign and not stopped:
            violation = RuleViolation(
                type='stop_sign',
                timestep=timestep,
                position=position,
                severity='critical',
                description='Failed to stop at stop sign'
            )
            self.violations.append(violation)
            return violation
        
        return None
    
    def check_speed_limit(
        self,
        position: Tuple[float, float],
        current_speed: float,
        speed_limit: float,
        timestep: int
    ) -> Optional[RuleViolation]:
        """
        Check for speed limit violation.
        
        Args:
            position: Current position
            current_speed: Current speed (m/s)
            speed_limit: Speed limit (m/s)
            timestep: Current timestep
            
        Returns:
            RuleViolation if violation occurred
        """
        if current_speed > speed_limit + self.speed_limit_threshold:
            excess_speed = current_speed - speed_limit
            
            if excess_speed > 5.0:
                severity = 'major'
            else:
                severity = 'minor'
            
            violation = RuleViolation(
                type='speed_limit',
                timestep=timestep,
                position=position,
                severity=severity,
                description=f'Exceeded speed limit by {excess_speed:.1f} m/s'
            )
            self.violations.append(violation)
            return violation
        
        return None
    
    def check_lane_departure(
        self,
        position: Tuple[float, float],
        lane_center: Tuple[float, float],
        timestep: int
    ) -> Optional[RuleViolation]:
        """
        Check for lane departure.
        
        Args:
            position: Current position
            lane_center: Center of current lane
            timestep: Current timestep
            
        Returns:
            RuleViolation if violation occurred
        """
        distance_from_center = np.sqrt(
            (position[0] - lane_center[0])**2 +
            (position[1] - lane_center[1])**2
        )
        
        if distance_from_center > self.lane_departure_threshold:
            violation = RuleViolation(
                type='lane_departure',
                timestep=timestep,
                position=position,
                severity='minor',
                description=f'Departed from lane by {distance_from_center:.2f}m'
            )
            self.violations.append(violation)
            return violation
        
        return None
    
    def check_wrong_way(
        self,
        heading: float,
        lane_direction: float,
        timestep: int,
        position: Tuple[float, float]
    ) -> Optional[RuleViolation]:
        """
        Check for wrong-way driving.
        
        Args:
            heading: Vehicle heading (radians)
            lane_direction: Expected lane direction (radians)
            timestep: Current timestep
            position: Current position
            
        Returns:
            RuleViolation if violation occurred
        """
        # Normalize angle difference to [-pi, pi]
        angle_diff = np.arctan2(
            np.sin(heading - lane_direction),
            np.cos(heading - lane_direction)
        )
        
        # Check if driving opposite direction (>90 degrees off)
        if abs(angle_diff) > np.pi / 2:
            violation = RuleViolation(
                type='wrong_way',
                timestep=timestep,
                position=position,
                severity='critical',
                description='Driving in wrong direction'
            )
            self.violations.append(violation)
            return violation
        
        return None
    
    def check_crosswalk_violation(
        self,
        position: Tuple[float, float],
        in_crosswalk: bool,
        pedestrian_present: bool,
        timestep: int
    ) -> Optional[RuleViolation]:
        """
        Check for crosswalk violation.
        
        Args:
            position: Current position
            in_crosswalk: Whether vehicle is in crosswalk
            pedestrian_present: Whether pedestrian is in crosswalk
            timestep: Current timestep
            
        Returns:
            RuleViolation if violation occurred
        """
        if in_crosswalk and pedestrian_present:
            violation = RuleViolation(
                type='crosswalk',
                timestep=timestep,
                position=position,
                severity='major',
                description='Entered crosswalk with pedestrian present'
            )
            self.violations.append(violation)
            return violation
        
        return None
    
    def get_violations(self) -> List[RuleViolation]:
        """Get all recorded violations."""
        return self.violations
    
    def get_violation_summary(self) -> Dict[str, int]:
        """
        Get summary of violations by type.
        
        Returns:
            Dictionary mapping violation type to count
        """
        summary = {}
        for violation in self.violations:
            summary[violation.type] = summary.get(violation.type, 0) + 1
        return summary
