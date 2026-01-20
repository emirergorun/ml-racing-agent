from __future__ import annotations

import time
from .roundabout_setup import get_roundabout_env


def run_untrained_test(episodes: int = 5) -> None:
    env = get_roundabout_env(render_mode="human")


    for ep in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        step_count = 0


        while not (done or truncated):
            # bazı makinelerde human render zaten otomatik ama yine de çağırıyoruz
            env.render()

            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)

            step_count += 1
            time.sleep(0.03)  # pencere anında kapanmasın diye


    env.close()


if __name__ == "__main__":
    run_untrained_test()
