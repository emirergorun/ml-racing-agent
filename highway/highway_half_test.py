import os
import time
from stable_baselines3 import PPO
from .highway_setup import get_highway_env
from common_utils import load_config

def run_half_test(episodes: int = 5):
    # 1. Config yükle ve Ortamı GÖRSEL modda (human) başlat
    config = load_config("highway")
    env = get_highway_env(render_mode="human")
    
    # 2. Kaydedilen modelin yolunu belirle
    model_path = os.path.join("highway", "models", "highway_half_model.zip")
    
    # Model dosyası var mı kontrol et
    if not os.path.exists(model_path):
        return

    # 3. Eğitilmiş modeli yükle
    model = PPO.load(model_path, env=env)
    
    
    for ep in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        total_reward = 0
        
        while not (done or truncated):
            # Ajan rastgele değil, modelin tahminiyle hareket ediyor
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            
            total_reward += reward
            env.render() # Simülasyonu izle
            
    
    env.close()

if __name__ == "__main__":
    run_half_test()