"""
Configuration management for imitation learning system.
Handles loading, validation, and merging of YAML configurations.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from copy import deepcopy


class Config:
    """Configuration class for managing experiment settings."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        """
        Initialize configuration from dictionary.
        
        Args:
            config_dict: Configuration dictionary
        """
        self._config = config_dict
        self._frozen = False
        
    def __getattr__(self, key: str) -> Any:
        """Access configuration values as attributes."""
        if key.startswith('_'):
            return object.__getattribute__(self, key)
        
        if key in self._config:
            value = self._config[key]
            if isinstance(value, dict):
                return Config(value)
            return value
        raise AttributeError(f"Configuration has no attribute '{key}'")
    
    def __getitem__(self, key: str) -> Any:
        """Access configuration values as dictionary items."""
        value = self._config[key]
        if isinstance(value, dict):
            return Config(value)
        return value
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists in configuration."""
        return key in self._config
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value with default."""
        try:
            return self[key]
        except KeyError:
            return default
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return deepcopy(self._config)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        if self._frozen:
            raise RuntimeError("Cannot update frozen configuration")
        self._deep_update(self._config, updates)
    
    def freeze(self) -> None:
        """Freeze configuration to prevent further modifications."""
        self._frozen = True
    
    @staticmethod
    def _deep_update(base: Dict, updates: Dict) -> None:
        """Recursively update nested dictionaries."""
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                Config._deep_update(base[key], value)
            else:
                base[key] = value
    
    def __repr__(self) -> str:
        return f"Config({self._config})"


def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Config object
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def load_configs(*config_paths: str) -> Config:
    """
    Load and merge multiple configuration files.
    Later configs override earlier ones.
    
    Args:
        *config_paths: Paths to YAML configuration files
        
    Returns:
        Merged Config object
    """
    if not config_paths:
        raise ValueError("At least one configuration path required")
    
    base_config = load_config(config_paths[0])
    
    for config_path in config_paths[1:]:
        config = load_config(config_path)
        base_config.update(config.to_dict())
    
    return base_config


def save_config(config: Config, save_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Config object to save
        save_path: Path to save YAML file
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)


def get_default_config_dir() -> Path:
    """Get the default configuration directory."""
    # Assuming this file is in src/common/
    return Path(__file__).parent.parent.parent / "configs"


def validate_config(config: Config, required_keys: list) -> None:
    """
    Validate that configuration contains required keys.
    
    Args:
        config: Config object to validate
        required_keys: List of required key paths (e.g., "training.batch_size")
        
    Raises:
        ValueError: If required key is missing
    """
    for key_path in required_keys:
        keys = key_path.split('.')
        current = config
        
        for key in keys:
            if key not in current:
                raise ValueError(f"Required configuration key missing: {key_path}")
            current = current[key]


def merge_with_cli_args(config: Config, args: Dict[str, Any]) -> Config:
    """
    Merge configuration with command-line arguments.
    CLI args override config values.
    
    Args:
        config: Base configuration
        args: Dictionary of CLI arguments
        
    Returns:
        Updated Config object
    """
    config_copy = Config(config.to_dict())
    
    # Filter out None values from args
    filtered_args = {k: v for k, v in args.items() if v is not None}
    
    config_copy.update(filtered_args)
    return config_copy
