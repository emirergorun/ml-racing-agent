import os

from stable_baselines3 import PPO

from .roundabout_setup import get_roundabout_env


def run_half_test(episodes: int = 5) -> None:
    # 1) Ortamı görsel modda başlat
    env = get_roundabout_env(render_mode="human")

    # 2) Model yolu
    model_path = os.path.join("roundabout", "models", "roundabout_half_model.zip")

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

        while not (done or truncated):
            env.render()
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += float(reward)

    env.close()

if __name__ == "__main__":
    run_half_test()
