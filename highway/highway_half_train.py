import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from .highway_setup import get_highway_env
from common_utils import load_config


# -------------------------
# ENV FACTORY
# -------------------------
def make_env():
    def _init():
        env = get_highway_env()  # render KAPALI
        
        # --- CUSTOM REWARD / ENV CONFIG ---
        custom_config = {
            "collision_reward": -1.0,        # Çarpma kötü ama oyun kilitlenmez
            "high_speed_reward": 4.0,        # Hız istiyoruz ama ulaşılabilir
            "lane_change_reward": 0.4,       # Lane change gerçekten cazip
            "reward_speed_range": [25, 40],  # 25’ten sonra hız ödüllü
            "vehicles_count": 60,            # Sollama mecbur
        }

        env.unwrapped.configure(custom_config)
        env.reset()
        return env

    return _init


def train_half():
    config = load_config("highway")

    # -------------------------
    # PARALLEL ENV
    # -------------------------
    N_ENVS = 4
    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])

    # -------------------------
    # PPO MODEL
    # -------------------------
    model = PPO(
        config["policy"],
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=5,
        gamma=0.99,
        ent_coef=0.03,              # 🔥 KRİTİK: keşfi açar
        tensorboard_log="./highway/logs/"
    )

    # -------------------------
    # TRAINING
    # -------------------------
    model.learn(total_timesteps=config["half_trained_steps"])

    # -------------------------
    # SAVE
    # -------------------------
    os.makedirs("highway/models", exist_ok=True)
    model.save("highway/models/highway_half_model")

    env.close()


if __name__ == "__main__":
    train_half()
