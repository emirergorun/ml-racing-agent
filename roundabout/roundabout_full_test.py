from __future__ import annotations

import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .roundabout_setup import get_roundabout_env
from .roundabout_full_train import SpeedFloorRewardWrapper


def make_env_render():
    """
    Full-train ile aynı env config + aynı wrapper,
    ama render_mode='human' açık.
    """
    def _init():
        env = get_roundabout_env(render_mode="human")

        # Full train'dekiyle aynı custom_config
        custom_config = {
            "collision_reward": -15.0,
            "high_speed_reward": 5.0,
            "reward_speed_range": [25, 40],
            "lane_change_reward": 0.06,
            "right_lane_reward": 0.08,
            "vehicles_count": 25,
            "duration": 60,
        }

        env.unwrapped.configure(custom_config)
        env.reset()

        # Full train'dekiyle aynı wrapper paramları
        env = SpeedFloorRewardWrapper(
            env,
            speed_floor=28.0,
            floor_penalty=0.10,
            crash_penalty=60.0,
        )
        return env

    return _init


def run_full_test(episodes: int = 5) -> None:
    model_path = os.path.join("roundabout", "models", "roundabout_full_model.zip")
    vecnorm_path = os.path.join("roundabout", "models", "vecnormalize.pkl")

    if not os.path.exists(model_path):
        return

    if not os.path.exists(vecnorm_path):
        return

    # 1) Render açık env
    env = DummyVecEnv([make_env_render()])

    # 2) VecNormalize load
    env = VecNormalize.load(vecnorm_path, env)
    env.training = False
    env.norm_reward = False

    # 3) Model load
    model = PPO.load(model_path, env=env)

    # 4) Episodes
    for ep in range(episodes):
        obs = env.reset()
        done = [False]
        total_reward = 0.0
        step_count = 0

        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += float(reward[0])
            step_count += 1

            # Render (pencere)
            env.envs[0].render()


    env.close()


if __name__ == "__main__":
    run_full_test()
