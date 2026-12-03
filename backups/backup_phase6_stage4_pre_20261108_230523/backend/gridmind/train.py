import sys, json, time, numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from .env import GridMindEnv
class Progress(BaseCallback):
    def __init__(s, path): super().__init__(); s.path = path; s.rewards = []
    def _on_step(s):
        for i in s.locals.get("infos", []):
            if "episode" in i: s.rewards.append(float(i["episode"]["r"]))
        if s.n_calls % 2000 == 0:
            json.dump(dict(timesteps=s.num_timesteps, rewards=s.rewards), open(s.path, "w"))
        return True
def train(name, use_forecast, safety, steps=60000, seed=0, lr=3e-4, out="models", stop_flag=None):
    env = Monitor(GridMindEnv(use_forecast, safety, seed=seed))
    m = PPO("MlpPolicy", env, learning_rate=lr, n_steps=1008, batch_size=168, gamma=0.99, ent_coef=0.005, seed=seed,
            policy_kwargs=dict(net_arch=[64, 64]), device="cpu", verbose=0)
    cb = Progress(f"results/train_{name}.json"); m.learn(steps, callback=cb)
    m.save(f"{out}/{name}"); json.dump(dict(timesteps=steps, rewards=cb.rewards), open(f"results/train_{name}.json", "w")); return m
if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
    for n, f, s in [("ppo_nofc", False, False), ("ppo_fc", True, False), ("ppo_fc_safe", True, True)]:
        t = time.time(); train(n, f, s, steps); print(n, "trained", round(time.time() - t), "s")
