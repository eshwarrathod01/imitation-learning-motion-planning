"""
Curriculum learning implementation.
Progressively train on increasingly difficult scenarios.
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, List
from pathlib import Path

from src.common.logger import Logger
from src.common.config import Config
from src.algorithms.behavior_cloning import BehaviorCloning
from src.evaluation.evaluator import PolicyEvaluator
from src.simulation.scenario_manager import ScenarioManager


class CurriculumTrainer:
    """Manage curriculum learning across stages."""
    
    def __init__(
        self,
        policy_trainer: BehaviorCloning,
        evaluator: PolicyEvaluator,
        scenario_manager: ScenarioManager,
        config: Config,
        logger: Logger
    ):
        """
        Initialize curriculum trainer.
        
        Args:
            policy_trainer: BC or DAgger trainer
            evaluator: Policy evaluator
            scenario_manager: Scenario manager
            config: Curriculum configuration
            logger: Logger instance
        """
        self.policy_trainer = policy_trainer
        self.evaluator = evaluator
        self.scenario_manager = scenario_manager
        self.config = config
        self.logger = logger
        
        self.stages = config.curriculum.stages
        self.current_stage = 0
        
        self.progression_config = config.curriculum.progression
        self.auto_advance = self.progression_config.auto_advance
        self.min_episodes = self.progression_config.min_episodes_before_advance
        self.eval_episodes = self.progression_config.evaluation_episodes
    
    def train(self, initial_dataloader: DataLoader) -> None:
        """
        Train policy through curriculum stages.
        
        Args:
            initial_dataloader: Initial training data
        """
        self.logger.info("Starting curriculum learning")
        self.logger.info(f"Total stages: {len(self.stages)}")
        
        for stage_idx, stage_config in enumerate(self.stages):
            self.current_stage = stage_idx
            stage_name = stage_config['name']
            
            self.logger.info(f"\n{'='*70}")
            self.logger.info(f"CURRICULUM STAGE {stage_idx+1}/{len(self.stages)}: {stage_name}")
            self.logger.info(f"Description: {stage_config['description']}")
            self.logger.info(f"{'='*70}\n")
            
            # Train on stage
            self._train_stage(stage_config, initial_dataloader)
            
            # Evaluate on stage
            eval_results = self._evaluate_stage(stage_config)
            
            # Check if ready to advance
            if stage_idx < len(self.stages) - 1:
                ready_to_advance = self.scenario_manager.check_stage_completion(
                    stage_idx,
                    eval_results
                )
                
                if ready_to_advance:
                    self.logger.info(f"✓ Stage {stage_name} completed successfully!")
                    if self.auto_advance:
                        self.logger.info("Advancing to next stage...")
                        self.scenario_manager.advance_stage()
                    else:
                        self.logger.info("Waiting for manual advancement...")
                        break
                else:
                    self.logger.warning(
                        f"Stage {stage_name} not yet completed. "
                        f"Continue training or adjust thresholds."
                    )
                    if not self.auto_advance:
                        break
        
        self.logger.info("\n" + "="*70)
        self.logger.info("Curriculum learning completed!")
        self.logger.info("="*70)
    
    def _train_stage(
        self,
        stage_config: Dict,
        dataloader: DataLoader
    ) -> None:
        """
        Train policy on a curriculum stage.
        
        Args:
            stage_config: Stage configuration
            dataloader: Training data loader
        """
        num_epochs = self.config.training.stage_training.epochs_per_stage
        
        self.logger.info(f"Training for {num_epochs} epochs on stage scenarios...")
        
        # Train
        self.policy_trainer.train(
            train_loader=dataloader,
            val_loader=None,
            num_epochs=num_epochs
        )
        
        # Save stage checkpoint
        stage_name = stage_config['name']
        checkpoint_path = Path(self.policy_trainer.checkpoint_dir) / f"stage_{stage_name}.pth"
        self.policy_trainer.save_checkpoint()
        self.logger.info(f"Stage checkpoint saved to {checkpoint_path}")
    
    def _evaluate_stage(self, stage_config: Dict) -> Dict:
        """
        Evaluate policy on stage scenarios.
        
        Args:
            stage_config: Stage configuration
            
        Returns:
            Evaluation results
        """
        stage_name = stage_config['name']
        max_episodes = stage_config.get('max_episodes', 100)
        
        self.logger.info(
            f"Evaluating on {self.eval_episodes} episodes "
            f"(max: {max_episodes})..."
        )
        
        # Get scenarios for this stage
        scenarios = self.scenario_manager.get_stage_scenarios(self.current_stage)
        
        # Evaluate on each scenario
        all_results = {}
        for scenario in scenarios:
            scenario_dict = {
                'name': scenario.name,
                'num_episodes': min(self.eval_episodes, max_episodes)
            }
            
            episode_metrics = self.evaluator.evaluate_scenario(
                scenario_dict,
                scenario_dict['num_episodes']
            )
            
            # Aggregate
            aggregated = self.evaluator.metrics_computer.aggregate_metrics(
                episode_metrics
            )
            
            all_results[scenario.name] = aggregated
        
        # Compute stage-level metrics (average across scenarios)
        stage_metrics = self._aggregate_stage_results(all_results)
        
        # Log results
        self.logger.info(f"\nStage evaluation results:")
        self.logger.info(f"  Success rate: {stage_metrics['success_rate']:.2%}")
        self.logger.info(f"  Collision rate: {stage_metrics['collision_rate']:.2%}")
        self.logger.info(f"  Mean progress: {stage_metrics['mean_progress_ratio']:.2%}")
        
        # Log to tensorboard
        self.logger.log_scalar(
            f'curriculum/{stage_name}/success_rate',
            stage_metrics['success_rate'],
            self.current_stage
        )
        self.logger.log_scalar(
            f'curriculum/{stage_name}/collision_rate',
            stage_metrics['collision_rate'],
            self.current_stage
        )
        
        return stage_metrics
    
    def _aggregate_stage_results(self, scenario_results: Dict) -> Dict:
        """
        Aggregate results across scenarios.
        
        Args:
            scenario_results: Dictionary of scenario results
            
        Returns:
            Aggregated metrics
        """
        if not scenario_results:
            return {}
        
        # Average metrics across scenarios
        metrics_to_aggregate = [
            'success_rate',
            'collision_rate',
            'mean_progress_ratio'
        ]
        
        aggregated = {}
        for metric in metrics_to_aggregate:
            values = [
                results[metric]
                for results in scenario_results.values()
                if metric in results
            ]
            if values:
                aggregated[metric] = sum(values) / len(values)
        
        return aggregated
