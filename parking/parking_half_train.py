from __future__ import annotations

import os
import gymnasium as gym
from stable_baselines3 import SAC, PPO
from stable_baselines3.her import HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from .parking_setup import get_parking_env
from common_utils import load_config


class ActionScaleWrapper(gym.ActionWrapper):
    """
    SAC başta çok agresif aksiyon basıp hemen crash'letiyor.
    Action'ı ölçekleyip daha yumuşak sürüş sağlıyoruz.
    """
    def __init__(self, env: gym.Env, scale: float = 0.5):
        super().__init__(env)
        self.scale = float(scale)

    def action(self, action):
        return self.scale * action


def make_env():
    def _init():
        env = get_parking_env()
        env = ActionScaleWrapper(env, scale=0.6)
        return Monitor(env)
    return _init


def train_half() -> None:
    config = load_config("parking")
    total_steps = int(config["half_trained_steps"])
    algorithm = config.get("algorithm", "PPO").upper()

    # Off-policy (SAC) + HER + goal-based obs için daha stabil
    n_envs = 1
    checkpoint_freq = 100_000

    env = DummyVecEnv([make_env()])

    if algorithm in ["SAC_HER", "SAC+HER", "HER_SAC", "SAC-HER"]:
        learning_starts = 50_000

        model = SAC(
            "MultiInputPolicy",
            env,
            learning_rate=float(config.get("learning_rate", 1e-3)),
            buffer_size=int(1e6),
            batch_size=int(config.get("batch_size", 256)),
            tau=0.05,
            gamma=float(config.get("gamma", 0.95)),
            ent_coef="auto_0.2",
            train_freq=1,
            gradient_steps=1,
            learning_starts=learning_starts,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=8,
                goal_selection_strategy="future",
            ),
            policy_kwargs=dict(net_arch=[256, 256, 256]),
            verbose=1,
            tensorboard_log="./parking/logs/sac_her/",
            device="auto",
        )

    else:
        model = PPO(
            config["policy"],
            env,
            learning_rate=float(config.get("learning_rate", 3e-4)),
            batch_size=int(config.get("batch_size", 256)),
            gamma=float(config.get("gamma", 0.99)),
            verbose=1,
            tensorboard_log="./parking/logs/ppo/",
            device="auto",
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,  # n_envs=1 zaten
        save_path="./parking/checkpoints/",
        name_prefix=f"parking_{algorithm.lower()}",
        save_replay_buffer=False,
        save_vecnormalize=False,  # VecNormalize kullanmıyoruz
    )

    model.learn(
        total_timesteps=total_steps,
        callback=checkpoint_callback,
        progress_bar=False,
    )

    os.makedirs("./parking/models", exist_ok=True)
    model.save(f"./parking/models/parking_{algorithm.lower()}_half")

    env.close()


if __name__ == "__main__":
    train_half()
