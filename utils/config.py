"""
Centralized configuration loader for the curator system.
All scripts use this to load the standard config.yaml file.
"""
import os
import yaml
from pathlib import Path

def load_config(config_file: str = "config.yaml"):
    """
    Load configuration from specified config file.
    
    Args:
        config_file: Name of config file to load (default: config.yaml)
    
    Returns:
        dict: Configuration dictionary from config file
    
    Raises:
        FileNotFoundError: If config file is not found
        yaml.YAMLError: If config file is malformed
    """
    # Get the root directory of the project (where config files are located)
    project_root = Path(__file__).parent.parent
    config_path = project_root / config_file
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing {config_file}: {e}")

def get_config_value(key_path, default=None):
    """
    Get a specific configuration value using dot notation.
    
    Args:
        key_path (str): Dot-separated path to config value (e.g., 'teacher_model.model_name')
        default: Default value if key not found
    
    Returns:
        Configuration value or default
    """
    config = load_config()
    
    # Navigate through nested keys
    keys = key_path.split('.')
    value = config
    
    try:
        for key in keys:
            value = value[key]
        return value
    except (KeyError, TypeError):
        return default