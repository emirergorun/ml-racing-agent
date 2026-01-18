from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from .highway_setup import get_highway_env


def test_full_trained():
    # Render AÇIK env
    env = DummyVecEnv([
        lambda: get_highway_env(render_mode="human")
    ])

    model = PPO.load("highway/models/highway_full_model")

    obs = env.reset()

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)

        if done:
            obs = env.reset()


if __name__ == "__main__":
    test_full_trained()
