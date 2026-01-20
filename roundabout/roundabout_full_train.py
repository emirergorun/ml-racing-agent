from __future__ import annotations

import os
from typing import Any

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from .roundabout_setup import get_roundabout_env
from common_utils import load_config


# -------------------------
# WRAPPER: SPEED FLOOR + CRASH PENALTY
# -------------------------
class SpeedFloorRewardWrapper(gym.Wrapper):
    """
    Full-trained shaping:
    - kills slow/coward driving with a speed floor penalty
    - keeps crashes very expensive (in addition to env collision reward)
    """
    def __init__(
        self,
        env: gym.Env,
        speed_floor: float = 28.0,
        floor_penalty: float = 0.10,
        crash_penalty: float = 60.0,
    ) -> None:
        super().__init__(env)
        self.speed_floor = speed_floor
        self.floor_penalty = floor_penalty
        self.crash_penalty = crash_penalty

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # speed (ego vehicle)
        speed = None
        try:
            speed = float(self.env.unwrapped.vehicle.speed)
        except Exception:
            pass

        # punish slow driving (but not so hard that it can't brake)
        if speed is not None and speed < self.speed_floor:
            reward -= self.floor_penalty * (self.speed_floor - speed)

        # extra crash penalty
        crashed = False
        if isinstance(info, dict):
            crashed = bool(info.get("crashed", False))
        if crashed:
            reward -= self.crash_penalty

        return obs, reward, terminated, truncated, info


# -------------------------
# ENV FACTORY (NO ARCH CHANGE)
# -------------------------
def make_env():
    def _init():
        env = get_roundabout_env()  # render OFF

        # --- FULL TRAIN REWARD / ENV CONFIG ---
        # Roundabout: keep it challenging but learnable
        custom_config = {
            "collision_reward": -15.0,        # crash is bad
            "high_speed_reward": 5.0,         # speed is good
            "reward_speed_range": [25, 40],   # encourage decent speed
            "lane_change_reward": 0.06,       # not "lane change farming"
            "right_lane_reward": 0.08,        # don't stick left forever
            "vehicles_count": 25,             # denser than half, but not insane
            "duration": 60,                   # consistent with setup
        }

        env.unwrapped.configure(custom_config)
        env.reset()

        # wrapper shaping
        env = SpeedFloorRewardWrapper(
            env,
            speed_floor=28.0,
            floor_penalty=0.10,
            crash_penalty=60.0,
        )

        return env

    return _init


def train_full() -> None:
    config = load_config("roundabout")
    total_timesteps = int(config["full_trained_steps"])  # 400_000

    # -------------------------
    # PARALLEL ENV
    # -------------------------
    n_envs = 4
    env = SubprocVecEnv([make_env() for _ in range(n_envs)])

    # Normalize observations (good), don't normalize reward (keep penalties meaningful)
    env = VecNormalize(env, norm_obs=True, norm_reward=False)

    # -------------------------
    # PPO MODEL (full stage)
    # -------------------------
    model = PPO(
        config["policy"],
        env,
        verbose=1,
        learning_rate=float(config.get("learning_rate", 3e-4)),
        batch_size=int(config.get("batch_size", 256)),
        gamma=float(config.get("gamma", 0.99)),

        # Full-training knobs (stronger than half)
        n_steps=1024,
        n_epochs=10,
        ent_coef=0.012,          # explore but not chaotic
        gae_lambda=0.95,
        clip_range=0.2,
        max_grad_norm=0.5,
        tensorboard_log="./roundabout/logs/",
    )

    # -------------------------
    # CHECKPOINTS (optional but useful)
    # -------------------------
    checkpoint_callback = CheckpointCallback(
        save_freq=50 * 1024 * n_envs,  # every ~50 iterations
        save_path="./roundabout/checkpoints/",
        name_prefix="roundabout_model",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    # -------------------------
    # TRAIN
    # -------------------------
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)

    # -------------------------
    # SAVE FINAL (.zip) + VecNormalize stats
    # -------------------------
    os.makedirs("roundabout/models", exist_ok=True)
    model.save("roundabout/models/roundabout_full_model")
    env.save("roundabout/models/vecnormalize.pkl")

    env.close()


if __name__ == "__main__":
    train_full()
