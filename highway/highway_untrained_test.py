from .highway_setup import get_highway_env

def run_untrained_test(episodes: int = 5) -> None:
    env = get_highway_env(render_mode="human") 
    
    for _ in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        while not (done or truncated):
            env.render() 
            action = env.action_space.sample() 
            obs, reward, done, truncated, info = env.step(action)
    env.close()

# EKSİK OLAN KISIM BURASI:
if __name__ == "__main__":
    run_untrained_test()