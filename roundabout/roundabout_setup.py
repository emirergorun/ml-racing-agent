import gymnasium as gym
import highway_env  # noqa: F401  (env register olsun diye)
from common_utils import wrap_env
from typing import Optional


def get_roundabout_env(render_mode: Optional[str] = None) -> gym.Env:
    """
    Temel Roundabout ortamını oluşturur.
    Ödül (Reward) konfigürasyonu train dosyalarında özelleştirilecektir.
    """
    env = gym.make("roundabout-v0", render_mode=render_mode)

    # 🔧 ROUNDABOUT STABLE CONFIG
    config = {
        "observation": {"type": "Kinematics"},
        "action": {"type": "DiscreteMetaAction"},

        # Trafik
        "vehicles_count": 15,

        # 🔥 KRİTİK FIXLER
        "offroad_terminal": True,        # Yoldan çıkınca episode bitsin
        "terminate_on_collision": True,  # Çarpışmada bitir
        "on_road_reward": 1.0,           # Yolda kalmak ödüllü

        # Episode kontrolü
        "duration": 60,                  # Sonsuza gitmesin

        # Simülasyon
        "simulation_frequency": 15,
        "policy_frequency": 1,
    }

    env.unwrapped.configure(config)
    env.reset()

    return wrap_env(env)
