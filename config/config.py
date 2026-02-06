import yaml
import os
import os.path as osp


def load_config(config_path='config/config.yaml'):
    """
    Simple configuration loader
    Loads YAML config file and creates necessary directories
    """
    # Load YAML configuration file
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # Check and create output directories if specified in config
    if 'result_dir' in cfg:
        check_dir(cfg['result_dir'])
    if 'log_dir' in cfg:
        check_dir(cfg['log_dir'])
    if 'model_dir' in cfg:
        check_dir(cfg['model_dir'])

    return cfg


def check_dir(folder):
    """Check if directory exists, create if it doesn't"""
    if not osp.exists(folder):
        print(f'Creating directory: {folder}')
        os.makedirs(folder, exist_ok=True)
