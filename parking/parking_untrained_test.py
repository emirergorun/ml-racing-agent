from __future__ import annotations

import time
import numpy as np

from .parking_setup import get_parking_env


def run_untrained_test(episodes: int = 5) -> None:
    env = get_parking_env(render_mode="human")

    for ep in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        step_count = 0

        while not (done or truncated):
            env.render()

            # Parking continuous action => random continuous action üretelim
            action = env.action_space.sample()

            # Bazı continuous space’lerde dtype/shape hassas olabiliyor
            if isinstance(action, np.ndarray):
                action = action.astype(np.float32)

            obs, reward, done, truncated, info = env.step(action)
            step_count += 1

            # pencere şıp diye akmasın
            time.sleep(0.03)

    env.close()

if __name__ == "__main__":
    run_untrained_test()
