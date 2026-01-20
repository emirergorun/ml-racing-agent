from .parking_setup import get_parking_env

env = get_parking_env()
obs, info = env.reset()

for t in range(5000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        print("DONE at step:", t + 1)
        print("terminated:", terminated, "truncated:", truncated)
        print("info:", info)
        break
else:
    print("5000 step oldu, hala done yok ❌")
