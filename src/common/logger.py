"""
Logging utilities for imitation learning system.
Provides structured logging with multiple backends (console, file, tensorboard).
"""

import os
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json


class Logger:
    """Multi-backend logger for training and evaluation."""
    
    def __init__(
        self,
        name: str,
        log_dir: Optional[str] = None,
        level: int = logging.INFO,
        use_tensorboard: bool = False,
        use_console: bool = True,
        use_file: bool = True
    ):
        """
        Initialize logger.
        
        Args:
            name: Logger name
            log_dir: Directory for log files
            level: Logging level
            use_tensorboard: Enable tensorboard logging
            use_console: Enable console logging
            use_file: Enable file logging
        """
        self.name = name
        self.log_dir = Path(log_dir) if log_dir else None
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers.clear()
        
        # Console handler
        if use_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        # File handler
        if use_file and log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = self.log_dir / f"{name}_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        
        # Tensorboard writer
        self.writer = None
        if use_tensorboard and log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.log_dir))
                self.logger.info(f"Tensorboard logging enabled at {self.log_dir}")
            except ImportError:
                self.logger.warning("Tensorboard not available. Install with: pip install tensorboard")
        
        # Metrics storage for JSON export
        self.metrics_history = []
        
    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self.logger.debug(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
    
    def critical(self, message: str) -> None:
        """Log critical message."""
        self.logger.critical(message)
    
    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """
        Log scalar value to tensorboard.
        
        Args:
            tag: Metric name
            value: Metric value
            step: Global step
        """
        if self.writer:
            self.writer.add_scalar(tag, value, step)
        
        # Also store for JSON export
        self.metrics_history.append({
            'step': step,
            'tag': tag,
            'value': value,
            'timestamp': datetime.now().isoformat()
        })
    
    def log_scalars(self, tag: str, values: Dict[str, float], step: int) -> None:
        """
        Log multiple scalar values to tensorboard.
        
        Args:
            tag: Main tag name
            values: Dictionary of metric names and values
            step: Global step
        """
        if self.writer:
            self.writer.add_scalars(tag, values, step)
        
        for key, value in values.items():
            self.metrics_history.append({
                'step': step,
                'tag': f"{tag}/{key}",
                'value': value,
                'timestamp': datetime.now().isoformat()
            })
    
    def log_histogram(self, tag: str, values, step: int) -> None:
        """
        Log histogram to tensorboard.
        
        Args:
            tag: Histogram name
            values: Array-like values
            step: Global step
        """
        if self.writer:
            self.writer.add_histogram(tag, values, step)
    
    def log_image(self, tag: str, image, step: int) -> None:
        """
        Log image to tensorboard.
        
        Args:
            tag: Image name
            image: Image tensor (C, H, W)
            step: Global step
        """
        if self.writer:
            self.writer.add_image(tag, image, step)
    
    def log_metrics(self, metrics: Dict[str, Any], step: int, prefix: str = "") -> None:
        """
        Log multiple metrics at once.
        
        Args:
            metrics: Dictionary of metrics
            step: Global step
            prefix: Prefix for metric names
        """
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                tag = f"{prefix}/{key}" if prefix else key
                self.log_scalar(tag, value, step)
    
    def log_hyperparameters(self, hparams: Dict[str, Any], metrics: Dict[str, float]) -> None:
        """
        Log hyperparameters and their results.
        
        Args:
            hparams: Hyperparameter dictionary
            metrics: Final metrics dictionary
        """
        if self.writer:
            self.writer.add_hparams(hparams, metrics)
    
    def save_metrics_json(self, filename: str = "metrics.json") -> None:
        """
        Save all logged metrics to JSON file.
        
        Args:
            filename: Name of JSON file
        """
        if self.log_dir and self.metrics_history:
            filepath = self.log_dir / filename
            with open(filepath, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)
            self.logger.info(f"Metrics saved to {filepath}")
    
    def close(self) -> None:
        """Close logger and flush all handlers."""
        if self.writer:
            self.writer.close()
        
        # Save metrics to JSON
        if self.log_dir:
            self.save_metrics_json()
        
        for handler in self.logger.handlers:
            handler.close()


def get_logger(
    name: str,
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
    **kwargs
) -> Logger:
    """
    Get or create a logger instance.
    
    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level
        **kwargs: Additional arguments for Logger
        
    Returns:
        Logger instance
    """
    return Logger(name, log_dir, level, **kwargs)


def setup_experiment_logging(
    experiment_name: str,
    base_dir: str = "logs",
    config: Optional[Dict[str, Any]] = None
) -> Logger:
    """
    Setup logging for an experiment with timestamped directory.
    
    Args:
        experiment_name: Name of the experiment
        base_dir: Base directory for logs
        config: Configuration to save
        
    Returns:
        Logger instance
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(base_dir) / f"{experiment_name}_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration if provided
    if config is not None:
        config_file = log_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    logger = Logger(
        experiment_name,
        log_dir=str(log_dir),
        use_tensorboard=True,
        use_console=True,
        use_file=True
    )
    
    logger.info(f"Experiment: {experiment_name}")
    logger.info(f"Log directory: {log_dir}")
    
    return logger
