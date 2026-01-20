import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from .roundabout_setup import get_roundabout_env
from common_utils import load_config


# -------------------------
# ENV FACTORY
# -------------------------
def make_env():
    def _init():
        env = get_roundabout_env()  # render OFF

        # --- CUSTOM REWARD / ENV CONFIG (Half-Trained) ---
        # Roundabout daha zor bir ortam, o yüzden half aşamasında:
        # - Trafiği çok abartmıyoruz
        # - Hızı ödüllendiriyoruz ama kamikaze yapmıyoruz
        custom_config = {
            "collision_reward": -5.0,        # Çarpma ciddi kötü
            "high_speed_reward": 3.0,        # Hız ödüllü ama abartı değil
            "lane_change_reward": 0.10,      # Karar vermeyi teşvik eder
            "right_lane_reward": 0.05,       # Hep sola kaçmasın
            "reward_speed_range": [20, 35],  # Makul hız bandı
            "vehicles_count": 15,            # Başlangıç için ideal (setup'ta da buna yakın)
        }

        env.unwrapped.configure(custom_config)
        env.reset()
        return env

    return _init


def train_half() -> None:
    config = load_config("roundabout")

    # -------------------------
    # PARALLEL ENV
    # -------------------------
    n_envs = 4
    env = SubprocVecEnv([make_env() for _ in range(n_envs)])

    # -------------------------
    # PPO MODEL
    # -------------------------
    model = PPO(
        config["policy"],
        env,
        verbose=1,
        learning_rate=float(config["learning_rate"]),
        n_steps=512,
        batch_size=int(config["batch_size"]),
        n_epochs=5,
        gamma=float(config["gamma"]),
        ent_coef=0.03,  # keşif (half stage için iyi)
        tensorboard_log="./roundabout/logs/",
    )

    # -------------------------
    # TRAINING
    # -------------------------
    model.learn(total_timesteps=int(config["half_trained_steps"]))

    # -------------------------
    # SAVE (.zip)
    # -------------------------
    os.makedirs("roundabout/models", exist_ok=True)
    model.save("roundabout/models/roundabout_half_model")

    env.close()


if __name__ == "__main__":
    train_half()
