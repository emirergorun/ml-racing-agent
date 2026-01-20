from __future__ import annotations

import os

import numpy as np
from stable_baselines3 import PPO

from .parking_setup import get_parking_env


def run_half_test(episodes: int = 5) -> None:
    # 1) Görsel ortam
    env = get_parking_env(render_mode="human")

    # 2) Model yolu (.zip)
    model_path = os.path.join("parking", "models", "parking_half_model.zip")

    if not os.path.exists(model_path):
        env.close()
        return

    # 3) Modeli yükle
    model = PPO.load(model_path, env=env)

    # 4) Episode döngüsü
    for ep in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        total_reward = 0.0
        step_count = 0

        while not (done or truncated):
            env.render()

            action, _ = model.predict(obs, deterministic=True)

            # Continuous action: bazen dtype hassas olabiliyor
            if isinstance(action, np.ndarray):
                action = action.astype(np.float32)

            obs, reward, done, truncated, info = env.step(action)
            total_reward += float(reward)
            step_count += 1

    env.close()


if __name__ == "__main__":
    run_half_test()
