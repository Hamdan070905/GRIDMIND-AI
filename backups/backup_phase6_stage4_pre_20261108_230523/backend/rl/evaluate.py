"""Evaluate rule-based + trained PPO models on UNSEEN seeds; mean/std over seeds -> outputs/*.csv.
Usage: python -m rl.evaluate --models ppo=<run_dir> ppo_forecast=<run_dir> ppo_forecast_safe=<run_dir>"""
import argparse, sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController, run_episode
from rl.train import VARIANTS, ROOT

def evaluate(models: dict, seeds=range(100, 110)):
    rows = []
    rb = RuleBasedController()
    for sd in seeds:
        r = run_episode(GridMindEnv(use_forecast=False, use_safety=True), lambda e: rb.act(e), sd); rows.append(dict(controller="rule_based", seed=sd, **r))
    if models:
        from stable_baselines3 import PPO
        for variant, path in models.items():
            m = PPO.load(str(pathlib.Path(path)/"best_model.zip" if (pathlib.Path(path)/"best_model.zip").exists() else pathlib.Path(path)/"final_model.zip"))
            f, s = VARIANTS[variant]
            for sd in seeds:
                env = GridMindEnv(use_forecast=f, use_safety=s)
                obs, _ = env.reset(seed=sd); done = False
                while not done:
                    act, _ = m.predict(obs, deterministic=True); obs, _, te, tr, _ = env.step(act); done = te or tr
                rows.append(dict(controller=variant, seed=sd, **env.summary()))
    df = pd.DataFrame(rows); (ROOT/"outputs").mkdir(exist_ok=True)
    df.to_csv(ROOT/"outputs"/"evaluation_raw.csv", index=False)
    agg = df.drop(columns="seed").groupby("controller").agg(["mean", "std"]); agg.to_csv(ROOT/"outputs"/"evaluation_summary.csv")
    return df, agg

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--models", nargs="*", default=[]); a = p.parse_args()
    _, agg = evaluate(dict(x.split("=") for x in a.models)); print(agg.T.to_string())
