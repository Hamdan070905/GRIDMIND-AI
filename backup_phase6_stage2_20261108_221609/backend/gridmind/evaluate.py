import json, numpy as np, pandas as pd
from stable_baselines3 import PPO
from .env import GridMindEnv, rule_policy
SEEDS = [9001, 9002, 9003, 9004, 9005]  # unseen: training uses seeds base*100003+ep, never 9000s
def run(policy, uf, safety, seed, scn=None):
    e = GridMindEnv(uf, safety, fixed_seed=seed, scenario=scn); o, _ = e.reset(); d = False
    while not d:
        o, r, te, tr, _ = e.step(policy(o)); d = te or tr
    return e.summary()
def evaluate(scn=None):
    rows = []
    cfgs = [("E1 rule", None, False, False), ("E2 ppo_nofc", "ppo_nofc", False, False), ("E3 ppo_fc", "ppo_fc", True, False), ("E4 ppo_fc_safe", "ppo_fc_safe", True, True)]
    for name, f, uf, sf in cfgs:
        pol = rule_policy if f is None else (lambda m: (lambda o: m.predict(o, deterministic=True)[0]))(PPO.load(f"models/{f}"))
        for s in SEEDS: rows.append(dict(method=name, seed=s, scenario=scn or "nominal", **run(pol, uf, sf, s, scn)))
    return pd.DataFrame(rows)
if __name__ == "__main__":
    df = pd.concat([evaluate(None)] + [evaluate(s) for s in ["solar_failure", "demand_surge", "price_spike"]])
    df.to_csv("results/eval_raw.csv", index=False)
    g = df.groupby(["scenario", "method"]).agg(["mean", "std"]).drop(columns="seed"); g.to_csv("results/eval_summary.csv"); print(g.round(3).to_string())
