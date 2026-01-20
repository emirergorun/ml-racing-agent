from .parking_setup import get_parking_env

env = get_parking_env()

success = 0
crash = 0
total_steps = 0

for ep in range(200):
    obs, info = env.reset()
    done = False
    steps = 0

    while not done and steps < 300:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1

    total_steps += steps

    if info.get("is_success", False):
        success += 1
    if info.get("crashed", False):
        crash += 1

print("episodes:", 200)
print("success:", success)
print("crash:", crash)
print("avg_steps:", total_steps / 200)
