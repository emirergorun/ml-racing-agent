import gymnasium as gym
import highway_env
from common_utils import wrap_env
from typing import Optional

def get_highway_env(render_mode: Optional[str] = None) -> gym.Env:
    """
    Temel Highway ortamını oluşturur. 
    Ödül (Reward) konfigürasyonu train dosyalarında özelleştirilecektir.
    """
    env = gym.make("highway-v0", render_mode=render_mode)
    
    # Sadece temel simülasyon ayarları
    config = {
        "observation": {"type": "Kinematics"},
        "action": {"type": "DiscreteMetaAction"},
        "lanes_count": 4,
        "vehicles_count": 50,
        "duration": 40,
        "simulation_frequency": 15,
        "policy_frequency": 1,
    }
    
    env.unwrapped.configure(config)
    env.reset()
    
    return wrap_env(env)