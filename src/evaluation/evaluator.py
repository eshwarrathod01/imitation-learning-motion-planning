"""
Evaluator for running policy evaluation in simulation.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json
import csv

from .metrics import MetricsComputer, EpisodeMetrics
from ..models.policy_net import PolicyNetwork
from ..common.logger import Logger


class PolicyEvaluator:
    """Evaluate policies in simulation environments."""
    
    def __init__(
        self,
        policy: PolicyNetwork,
        config: dict,
        device: torch.device,
        logger: Optional[Logger] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            policy: Policy network to evaluate
            config: Evaluation configuration
            device: Device for inference
            logger: Optional logger
        """
        self.policy = policy
        self.config = config
        self.device = device
        self.logger = logger
        
        self.metrics_computer = MetricsComputer(config.get('metrics', {}))
        
        # Output directory
        self.output_dir = Path(config.get('output_dir', 'evaluation_results'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def evaluate_scenario(
        self,
        scenario_config: dict,
        num_episodes: int
    ) -> List[EpisodeMetrics]:
        """
        Evaluate policy on a specific scenario.
        
        Args:
            scenario_config: Scenario configuration
            num_episodes: Number of episodes to run
            
        Returns:
            List of episode metrics
        """
        scenario_name = scenario_config.get('name', 'unknown')
        
        if self.logger:
            self.logger.info(
                f"Evaluating scenario: {scenario_name} ({num_episodes} episodes)"
            )
        
        episode_metrics_list = []
        
        for ep in range(num_episodes):
            # Run episode (placeholder - would interact with ROS/Gazebo)
            episode_data = self._run_episode(scenario_config)
            
            # Compute metrics
            metrics = self.metrics_computer.compute_episode_metrics(episode_data)
            episode_metrics_list.append(metrics)
            
            if self.logger and (ep + 1) % 10 == 0:
                self.logger.info(
                    f"  Episode {ep+1}/{num_episodes} completed"
                )
        
        return episode_metrics_list
    
    def evaluate_all_scenarios(self) -> Dict[str, Dict]:
        """
        Evaluate policy on all configured scenarios.
        
        Returns:
            Dictionary mapping scenario names to aggregated metrics
        """
        scenarios = self.config.get('scenarios', [])
        
        if not scenarios:
            raise ValueError("No scenarios configured for evaluation")
        
        if self.logger:
            self.logger.info(
                f"Starting evaluation on {len(scenarios)} scenarios"
            )
        
        all_results = {}
        
        for scenario in scenarios:
            scenario_name = scenario.get('name', 'unknown')
            num_episodes = scenario.get('num_episodes', 20)
            
            # Evaluate scenario
            episode_metrics = self.evaluate_scenario(scenario, num_episodes)
            
            # Aggregate metrics
            aggregated = self.metrics_computer.aggregate_metrics(episode_metrics)
            
            all_results[scenario_name] = {
                'aggregated': aggregated,
                'episodes': episode_metrics
            }
            
            # Log results
            if self.logger:
                self.logger.info(f"\nResults for {scenario_name}:")
                self.logger.info(f"  Success rate: {aggregated['success_rate']:.2%}")
                self.logger.info(f"  Collision rate: {aggregated['collision_rate']:.2%}")
                self.logger.info(f"  Mean progress: {aggregated['mean_progress_ratio']:.2%}")
        
        # Save results
        self._save_results(all_results)
        
        # Generate report
        if self.config.get('generate_report', True):
            self._generate_report(all_results)
        
        return all_results
    
    def _run_episode(self, scenario_config: dict) -> Dict:
        """
        Run a single episode in simulation.
        
        Args:
            scenario_config: Scenario configuration
            
        Returns:
            Episode data dictionary
        """
        # Placeholder implementation
        # In practice, this would:
        # 1. Reset simulation with scenario
        # 2. Run policy until episode ends
        # 3. Collect all trajectory data and events
        
        episode_data = {
            'positions': [(0, 0)],
            'velocities': [0.0],
            'accelerations': [0.0],
            'steering_angles': [0.0],
            'collisions': [],
            'violations': [],
            'goal_reached': False,
            'timeout': False,
            'episode_time': 0.0,
            'waypoints_completed': 0,
            'total_waypoints': 10,
            'final_distance_to_goal': 5.0
        }
        
        return episode_data
    
    def _save_results(self, results: Dict) -> None:
        """
        Save evaluation results to files.
        
        Args:
            results: Evaluation results dictionary
        """
        # Save as JSON
        json_file = self.output_dir / 'evaluation_results.json'
        
        # Convert EpisodeMetrics to dictionaries
        json_results = {}
        for scenario_name, scenario_data in results.items():
            json_results[scenario_name] = {
                'aggregated': scenario_data['aggregated'],
                'num_episodes': len(scenario_data['episodes'])
            }
        
        with open(json_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        if self.logger:
            self.logger.info(f"\nResults saved to {json_file}")
        
        # Save aggregated metrics as CSV
        self._save_csv(results)
    
    def _save_csv(self, results: Dict) -> None:
        """Save aggregated metrics as CSV."""
        csv_file = self.output_dir / 'aggregated_metrics.csv'
        
        if not results:
            return
        
        # Get all metric keys from first scenario
        first_scenario = next(iter(results.values()))
        metric_keys = list(first_scenario['aggregated'].keys())
        
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(['scenario'] + metric_keys)
            
            # Data rows
            for scenario_name, scenario_data in results.items():
                row = [scenario_name]
                for key in metric_keys:
                    row.append(scenario_data['aggregated'].get(key, ''))
                writer.writerow(row)
        
        if self.logger:
            self.logger.info(f"CSV results saved to {csv_file}")
    
    def _generate_report(self, results: Dict) -> None:
        """
        Generate markdown evaluation report.
        
        Args:
            results: Evaluation results
        """
        report_file = self.output_dir / 'evaluation_report.md'
        
        with open(report_file, 'w') as f:
            f.write("# Policy Evaluation Report\n\n")
            
            # Overall summary
            f.write("## Overall Summary\n\n")
            total_episodes = sum(
                len(data['episodes']) for data in results.values()
            )
            f.write(f"- Total scenarios: {len(results)}\n")
            f.write(f"- Total episodes: {total_episodes}\n\n")
            
            # Per-scenario results
            f.write("## Scenario Results\n\n")
            
            for scenario_name, scenario_data in results.items():
                agg = scenario_data['aggregated']
                
                f.write(f"### {scenario_name}\n\n")
                f.write(f"- **Episodes**: {agg['num_episodes']}\n")
                f.write(f"- **Success rate**: {agg['success_rate']:.2%}\n")
                f.write(f"- **Collision rate**: {agg['collision_rate']:.2%}\n")
                f.write(f"- **Mean progress**: {agg['mean_progress_ratio']:.2%}\n")
                f.write(f"- **Mean max jerk**: {agg['mean_max_longitudinal_jerk']:.2f} m/s³\n")
                f.write("\n")
        
        if self.logger:
            self.logger.info(f"Report generated: {report_file}")
