import gymnasium as gym
import highway_env  # noqa: F401  (env register olsun diye)
from typing import Optional

from common_utils import wrap_env


def get_parking_env(render_mode: Optional[str] = None) -> gym.Env:
    """
    Temel Parking ortamını oluşturur.
    Ödül (Reward) ve zorluk ayarları train dosyalarında özelleştirilecektir.
    """
    env = gym.make("parking-v0", render_mode=render_mode)

    config = {
    "observation": {
        "type": "KinematicsGoal",
        "features": ["x", "y", "vx", "vy", "cos_h", "sin_h"],
        "scales": [100, 100, 5, 5, 1, 1],
        "normalize": False,   
    },
    "action": {"type": "ContinuousAction"},

    # Kontrol daha sık olsun (crash çok düşer)
    "simulation_frequency": 15,
    "policy_frequency": 10,   # ← 5 yerine 15

    # Reward weights kalsın
    "reward_weights": [2.0, 2.0, 0.05, 0.05, 0.5, 0.5],

    # Episode daha uzun deneme şansı
    "duration": 300,

    # Çarpışma cezasını yumuşat + başarı ödülünü büyüt
    "collision_reward": -20,
    # "success_goal_reward": 50,

    "screen_width": 600,
    "screen_height": 300,
    "centering_position": [0.5, 0.5],
    "scaling": 7,
    "duration": 300,
	"episode_duration": 300,
}

    env.unwrapped.configure(config)
    env.reset()

    return env
