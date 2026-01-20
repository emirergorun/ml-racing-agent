from .parking_setup import get_parking_env

env = get_parking_env()
obs, info = env.reset()

print("OBS TYPE:", type(obs))
print("OBS KEYS:", obs.keys())
print("observation shape:", obs["observation"].shape)
print("achieved_goal shape:", obs["achieved_goal"].shape)
print("desired_goal shape:", obs["desired_goal"].shape)

print("observation:", obs["observation"])
print("achieved_goal:", obs["achieved_goal"])
print("desired_goal:", obs["desired_goal"])

# 1 episode random action ile niye bitiyor görelim
for t in range(300):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        print("\nDONE at step:", t)
        print("reward:", reward, "terminated:", terminated, "truncated:", truncated)
        print("info:", info)
        break
