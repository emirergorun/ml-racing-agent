from __future__ import annotations

import os
from typing import Any

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from .highway_setup import get_highway_env
from common_utils import load_config


class SpeedFloorRewardWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        speed_floor: float = 30.0,        # was 32.0
        floor_penalty: float = 0.10,      # was 0.2
        crash_penalty: float = 80.0,      # was 100.0
        fast_bonus: float = 0.0,          # was 0.5 (disable kamikaze trigger)
        fast_bonus_speed: float = 38.0,
    ) -> None:
        super().__init__(env)
        self.speed_floor = speed_floor
        self.floor_penalty = floor_penalty
        self.crash_penalty = crash_penalty
        self.fast_bonus = fast_bonus
        self.fast_bonus_speed = fast_bonus_speed

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)

        speed = None
        try:
            speed = float(self.env.unwrapped.vehicle.speed)
        except Exception:
            pass

        if speed is not None and speed < self.speed_floor:
            reward -= self.floor_penalty * (self.speed_floor - speed)

        if speed is not None and speed >= self.fast_bonus_speed:
            reward += self.fast_bonus

        crashed = False
        if isinstance(info, dict):
            crashed = bool(info.get("crashed", False))
        if crashed:
            reward -= self.crash_penalty

        return obs, reward, terminated, truncated, info


def make_env(
    collision_reward: float,
    high_speed_reward: float,
    reward_speed_min: int,
    reward_speed_max: int,
    vehicles_count: int,
    lane_change_reward: float,
    right_lane_reward: float,
    duration: int,
    simulation_frequency: int,
    policy_frequency: int,
    speed_floor: float,
    floor_penalty: float,
    crash_penalty: float,
    fast_bonus: float,
    fast_bonus_speed: float,
):
    def _init():
        env = get_highway_env()

        env.unwrapped.configure({
            "collision_reward": collision_reward,
            "high_speed_reward": high_speed_reward,
            "reward_speed_range": [reward_speed_min, reward_speed_max],
            "vehicles_count": vehicles_count,
            "lane_change_reward": lane_change_reward,
            "right_lane_reward": right_lane_reward,
            "duration": duration,
            "simulation_frequency": simulation_frequency,
            "policy_frequency": policy_frequency,
        })

        env.reset()

        env = SpeedFloorRewardWrapper(
            env,
            speed_floor=speed_floor,
            floor_penalty=floor_penalty,
            crash_penalty=crash_penalty,
            fast_bonus=fast_bonus,
            fast_bonus_speed=fast_bonus_speed,
        )

        return env

    return _init


def train_full() -> None:
    config = load_config("highway")
    total_timesteps = int(config["full_trained_steps"])

    # PPO Hyperparameters (same structure, only values kept reasonable)
    learning_rate = 5e-4
    batch_size = 128
    gamma = 0.99
    n_steps = 2048
    n_epochs = 10
    ent_coef = 0.03
    gae_lambda = 0.95
    clip_range = 0.2
    max_grad_norm = 0.5

    # Training
    n_envs = 4
    checkpoint_freq = 50  # every 50 iterations

    # Environment rewards (tuned: fast but not suicidal, and can go right)
    collision_reward = -40.0          # keep strong penalty
    high_speed_reward = 6.0           # was 8.0 (less kamikaze)
    reward_speed_min = 30             # was 32
    reward_speed_max = 45             # was 48
    vehicles_count = 45               # was 55 (learn first, increase later)
    lane_change_reward = 0.06         # was 0.15 (stop "lane-change farming")
    right_lane_reward = 0.10          # was 0.0 (gives a reason to return right)
    duration = 80
    simulation_frequency = 15
    policy_frequency = 5

    # Wrapper rewards (tuned: kill slow driving but allow braking)
    speed_floor = 30.0                # was 32.0
    floor_penalty = 0.10              # was 0.2
    crash_penalty = 80.0              # was 100.0
    fast_bonus = 0.0                  # was 0.5 (disable)
    fast_bonus_speed = 38.0

    env = SubprocVecEnv([
        make_env(
            collision_reward=collision_reward,
            high_speed_reward=high_speed_reward,
            reward_speed_min=reward_speed_min,
            reward_speed_max=reward_speed_max,
            vehicles_count=vehicles_count,
            lane_change_reward=lane_change_reward,
            right_lane_reward=right_lane_reward,
            duration=duration,
            simulation_frequency=simulation_frequency,
            policy_frequency=policy_frequency,
            speed_floor=speed_floor,
            floor_penalty=floor_penalty,
            crash_penalty=crash_penalty,
            fast_bonus=fast_bonus,
            fast_bonus_speed=fast_bonus_speed,
        )
        for _ in range(n_envs)
    ])

    env = VecNormalize(env, norm_obs=True, norm_reward=False)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        batch_size=batch_size,
        gamma=gamma,
        n_steps=n_steps,
        n_epochs=n_epochs,
        ent_coef=ent_coef,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        max_grad_norm=max_grad_norm,
        verbose=1,
        tensorboard_log="./highway/logs/",
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq * n_steps * n_envs,
        save_path="./highway/checkpoints/",
        name_prefix="highway_model",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint_callback,
    )

    os.makedirs("highway/models", exist_ok=True)
    model.save("highway/models/highway_full_model")
    env.save("highway/models/vecnormalize.pkl")

    env.close()


if __name__ == "__main__":
    train_full()
