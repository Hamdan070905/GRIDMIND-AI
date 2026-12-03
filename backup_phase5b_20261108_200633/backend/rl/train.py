"""PPO training (Stable-Baselines3), corrected: multiple distinct training weeks, 5 distinct validation weeks for checkpoint selection.
Usage (from backend/): python -m rl.train --variant ppo_forecast_safe --seed 11 --timesteps 200000 --device cpu"""
import argparse, json, time, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from rl.factory import VARIANTS, VAL_SEEDS, make_train_env, make_val_env
ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT/"models"/"phase5_corrected"          # original models/ checkpoints are never touched

def train(variant="ppo_forecast_safe", timesteps=200_000, seed=11, lr=3e-4, n_envs=4, n_steps=512, batch_size=256, gamma=0.99,
          ent_coef=0.005, net=(64, 64), eval_freq=20_000, ckpt_freq=100_000, device="cpu", out_root=None):
    run_id = f"{variant}_ts{seed}"; out = pathlib.Path(out_root or MODEL_ROOT)/run_id; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); env = make_train_env(variant, seed, n_envs)
    model = PPO("MlpPolicy", env, learning_rate=lr, n_steps=n_steps, batch_size=batch_size, gamma=gamma, ent_coef=ent_coef,
                policy_kwargs=dict(net_arch=list(net)), seed=seed, device=device, verbose=0)
    ev = EvalCallback(make_val_env(variant), best_model_save_path=str(out), log_path=str(out), eval_freq=max(eval_freq//n_envs, 1),
                      n_eval_episodes=len(VAL_SEEDS), deterministic=True)
    model.learn(timesteps, callback=[ev, CheckpointCallback(max(ckpt_freq//n_envs, 1), str(out), name_prefix="ckpt")])
    model.save(str(out/"final_model")); wall = time.time()-t0
    best_val = float("nan")
    if (out/"evaluations.npz").exists(): best_val = float(np.max(np.load(out/"evaluations.npz")["results"].mean(axis=1)))
    ep = [e["r"] for e in model.ep_info_buffer]
    rec = dict(run_id=run_id, variant=variant, train_seed=seed, validation_seeds=VAL_SEEDS, timesteps=timesteps, n_envs=n_envs, device=device,
               lr=lr, n_steps=n_steps, batch_size=batch_size, gamma=gamma, ent_coef=ent_coef, net=list(net), wall_seconds=round(wall, 1),
               best_validation_reward=best_val, last_train_episode_reward_mean=float(np.mean(ep)) if ep else float("nan"),
               model_dir=str(out.relative_to(ROOT)) if ROOT in out.parents else str(out))
    (out/"run_record.json").write_text(json.dumps(rec, indent=1)); return rec

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--variant", default="ppo_forecast_safe", choices=VARIANTS)
    p.add_argument("--timesteps", type=int, default=200_000); p.add_argument("--seed", type=int, default=11); p.add_argument("--device", default="cpu")
    a = p.parse_args(); print(train(a.variant, a.timesteps, a.seed, device=a.device))
