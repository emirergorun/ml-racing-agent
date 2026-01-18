import gymnasium as gym
import os
import yaml
import logging
from typing import Dict, Any

def load_config(env_name: str) -> Dict[str, Any]:
    """YAML dosyasından ilgili ortamın ayarlarını yükler."""
    config_path = "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)[env_name]

def setup_logging(env_name: str) -> logging.Logger:
    """Eğitim loglarını klasör içindeki training_log.txt'ye yazar."""
    log_path = os.path.join(env_name, "training_log.txt")
    
    # Logger yapılandırması
    logger = logging.getLogger(env_name)
    if not logger.handlers:
        handler = logging.FileHandler(log_path)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

def wrap_env(env: gym.Env) -> gym.Env:
    """
    Şu an için video kaydı tamamen devre dışıdır. 
    Sadece ham ortamı döner.
    """
    return env