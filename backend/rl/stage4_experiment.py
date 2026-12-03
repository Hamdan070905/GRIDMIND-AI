"""Phase 6 Stage 4: Comparative RL Evaluation and Benchmark Analysis.
Trains forecast-aware PPO controllers with XGBoost forecasts into models/phase6_stage4/
and executes controlled comparative evaluations across:
- Experiment A: Phase 5b ppo_safe (persistence mode)
- Experiment B: Phase 5b ppo_safe (xgboost diagnostic mode)
- Experiment C: Newly trained ppo_xgboost_safe (xgboost mode)
- Experiment D: Rule-based baseline with safety shield (persistence mode)
"""
import argparse, json, sys, pathlib, time
import numpy as np, pandas as pd
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController
from rl.factory import (
    VARIANTS, VAL_SEEDS, TEST_SEEDS, SCEN_SEEDS,
    SeedCycleWrapper, EpisodeSummaryCaptureWrapper
)
from rl.experiment import SCENARIOS, METRICS, rollout, rollout_vec_norm
from rl.train import (
    PolicyCollapseDiagnosticsCallback, VecNormalizeCheckpointCallback,
    save_run_record
)
from stable_baselines3.common.callbacks import BaseCallback

class SaveVecNormalizeOnBestCallback(BaseCallback):
    """Saves vec_normalize_best.pkl at the exact moment a new best validation model is saved."""
    def __init__(self, save_path: pathlib.Path, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        env = self.training_env
        if isinstance(env, VecNormalize):
            env.save(str(self.save_path / "vec_normalize_best.pkl"))
        return True
from forecast.models import load_forecaster
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS_P5B = ROOT / "models" / "phase5b"
MODELS_S4 = ROOT / "models" / "phase6_stage4"
OUT_S4 = ROOT / "outputs" / "phase6_stage4"
DOCS_S4 = ROOT / "docs" / "Phase_6" / "Stage_4"

STAGE4_TRAIN_SEEDS = [41, 42, 43]


def make_stage4_train_env(train_seed: int, n_envs: int = 4, forecaster = None, norm_obs: bool = True, norm_reward: bool = False, clip_obs: float = 10.0):
    """Creates training environment vector for forecast-aware PPO with XGBoost forecasts."""
    if forecaster is None:
        forecaster = load_forecaster()
    # Explicit first seeds: train_seed * 100_003 + i, strictly separate from validation and test seeds
    venv = DummyVecEnv([
        (lambda i=i: Monitor(GridMindEnv(
            use_forecast=True, use_safety=True,
            forecast_mode="xgboost", forecaster=forecaster,
            seed=train_seed * 100_003 + i
        ))) for i in range(n_envs)
    ])
    if norm_obs or norm_reward:
        venv = VecNormalize(venv, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=clip_obs)
    return venv


def make_stage4_val_env(forecaster = None, norm_obs: bool = True, norm_reward: bool = False, clip_obs: float = 10.0):
    """Creates validation environment vector for forecast-aware PPO."""
    if forecaster is None:
        forecaster = load_forecaster()
    venv = DummyVecEnv([
        lambda: Monitor(SeedCycleWrapper(
            GridMindEnv(
                use_forecast=True, use_safety=True,
                forecast_mode="xgboost", forecaster=forecaster
            ),
            VAL_SEEDS
        ))
    ])
    if norm_obs or norm_reward:
        venv = VecNormalize(venv, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=clip_obs)
        venv.training = False
    return venv


def make_eval_env(forecast_mode: str = "persistence", use_forecast: bool = True, use_safety: bool = True,
                  norm_path: Optional[pathlib.Path] = None, seeds: Optional[List[int]] = None,
                  forecaster = None):
    """Constructs evaluation vector for either persistence or xgboost forecast mode with frozen VecNormalize."""
    target_seeds = seeds if seeds is not None else TEST_SEEDS
    if forecast_mode == "xgboost" and forecaster is None:
        forecaster = load_forecaster()

    venv = DummyVecEnv([
        lambda: Monitor(EpisodeSummaryCaptureWrapper(SeedCycleWrapper(
            GridMindEnv(
                use_forecast=use_forecast, use_safety=use_safety,
                forecast_mode=forecast_mode, forecaster=forecaster
            ),
            target_seeds
        )))
    ])
    if norm_path and pathlib.Path(norm_path).exists():
        venv = VecNormalize.load(str(norm_path), venv)
        venv.training = False
        venv.norm_reward = False
    return venv


def train_stage4_model(seed: int, timesteps: int = 1_001_472, device: str = "cpu",
                       lr: float = 3e-4, n_envs: int = 4, n_steps: int = 512, batch_size: int = 256,
                       gamma: float = 0.99, ent_coef: float = 0.005, net: Tuple[int, int] = (64, 64),
                       eval_freq: int = 20_000, ckpt_freq: int = 100_000, is_smoke: bool = False,
                       resume_from: Optional[str] = None):
    """Trains a single ppo_xgboost_safe model using exact Phase 5b hyperparameters and frozen XGBoost forecaster.
    Supports resuming from existing checkpoints with restored normalization and optimizer state.
    """
    run_id = f"ppo_xgboost_safe_ts{seed}"
    out = MODELS_S4 / run_id
    out.mkdir(parents=True, exist_ok=True)

    status = "SMOKE_TEST" if is_smoke else "RUNNING"
    rec = {
        "run_id": run_id,
        "variant": "ppo_xgboost_safe",
        "train_seed": seed,
        "validation_seeds": VAL_SEEDS,
        "timesteps_target": timesteps,
        "timesteps_completed": 0,
        "status": status,
        "n_envs": n_envs,
        "device": device,
        "lr": lr,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "gamma": gamma,
        "ent_coef": ent_coef,
        "net": list(net),
        "norm_obs": True,
        "norm_reward": False,
        "wall_seconds": 0.0,
        "best_validation_reward": float("nan"),
        "last_train_episode_reward_mean": float("nan"),
        "model_dir": str(out.relative_to(ROOT)) if ROOT in out.parents else str(out),
        "diagnostics": {},
        "resumed_from": resume_from
    }
    save_run_record(out, rec)

    print(f"\n[STAGE 4 TRAIN] Starting {run_id} (Target: {timesteps} steps, device: {device}, resume: {resume_from})...")
    t0 = time.time()
    forecaster = load_forecaster()

    env = make_stage4_train_env(seed, n_envs=n_envs, forecaster=forecaster, norm_obs=True, norm_reward=False)
    val_env = make_stage4_val_env(forecaster=forecaster, norm_obs=True, norm_reward=False)

    resume_step_offset = 0
    if resume_from and pathlib.Path(resume_from).exists():
        p_res = pathlib.Path(resume_from)
        stem = p_res.stem  # e.g., "ckpt_300000_steps"
        step_str = stem.replace("ckpt_", "").replace("_steps", "")
        norm_step_file = p_res.parent / f"vec_normalize_{step_str}_steps.pkl"
        if not norm_step_file.exists():
            norm_step_file = p_res.parent / f"vec_normalize_{step_str}.pkl"
        if not norm_step_file.exists():
            norm_step_file = p_res.parent / "vec_normalize.pkl"

        if norm_step_file.exists() and isinstance(env, VecNormalize):
            env = VecNormalize.load(str(norm_step_file), env.venv)
            print(f"[STAGE 4 RESUME] Loaded VecNormalize statistics from {norm_step_file}")

        model = PPO.load(str(resume_from), env=env, device=device)
        resume_step_offset = model.num_timesteps
        print(f"[STAGE 4 RESUME] Loaded model weights and optimizer state from {resume_from} (starting at timestep {resume_step_offset})")
    else:
        model = PPO(
            "MlpPolicy", env, learning_rate=lr, n_steps=n_steps, batch_size=batch_size,
            gamma=gamma, ent_coef=ent_coef, policy_kwargs=dict(net_arch=list(net)),
            seed=seed, device=device, verbose=0
        )

    save_best_norm_cb = SaveVecNormalizeOnBestCallback(out)
    diag_cb = PolicyCollapseDiagnosticsCallback(check_freq=max(n_steps, 512))
    norm_cb = VecNormalizeCheckpointCallback(save_freq=max(ckpt_freq // n_envs, 1), save_path=str(out))
    
    # For fresh runs, log_path is `out` (which SB3 joins to `evaluations.npz`).
    # For resumed runs, use a separate file e.g. `evaluations_resume.npz` so the original history is preserved.
    eval_log_dir = str(out)
    eval_cb = EvalCallback(
        val_env, best_model_save_path=str(out), log_path=eval_log_dir,
        eval_freq=max(eval_freq // n_envs, 1), n_eval_episodes=len(VAL_SEEDS), deterministic=True,
        callback_on_new_best=save_best_norm_cb
    )

    if resume_from:
        # Separate evaluation history for resumed steps to prevent overwriting or out-of-order writes
        eval_cb.log_path = str(out / "evaluations_resume")

        # Restore historical best validation reward from existing evaluations.npz
        hist_ev_path = out / "evaluations.npz"
        if hist_ev_path.exists():
            try:
                hist_data = np.load(hist_ev_path)
                hist_means = hist_data["results"].mean(axis=1)
                hist_best_score = float(np.max(hist_means))
                best_idx = int(np.argmax(hist_means))
                best_step = int(hist_data["timesteps"][best_idx])
                
                # Check run_record if present for cross-validation
                rr_path = out / "run_record.json"
                if rr_path.exists():
                    rr = json.loads(rr_path.read_text())
                    rr_best = float(rr.get("best_validation_reward", float("nan")))
                    if not np.isnan(rr_best) and not np.isclose(hist_best_score, rr_best, atol=1e-5):
                        raise ValueError(f"Historical evaluation score mismatch in {out}: evaluations.npz={hist_best_score} vs run_record.json={rr_best}")

                eval_cb.best_mean_reward = hist_best_score
                print(f"[STAGE 4 RESUME] Restored historical best validation reward: {hist_best_score:.4f} (from step {best_step})")
            except Exception as e:
                print(f"[STAGE 4 RESUME ERROR] Failed to load/verify historical best reward: {e}")
                raise e
        else:
            print(f"[STAGE 4 RESUME WARNING] No prior evaluations.npz found at {hist_ev_path}; best_mean_reward remains {eval_cb.best_mean_reward}")

    ckpt_cb = CheckpointCallback(max(ckpt_freq // n_envs, 1), str(out), name_prefix="ckpt")

    callbacks = [eval_cb, ckpt_cb, diag_cb, norm_cb]

    remaining_steps = max(timesteps - resume_step_offset, 0)
    try:
        if remaining_steps > 0:
            model.learn(remaining_steps, callback=callbacks, reset_num_timesteps=(resume_from is None))
        rec["timesteps_completed"] = model.num_timesteps
        rec["status"] = "SMOKE_TEST" if is_smoke else "COMPLETED"
    except Exception as e:
        rec["status"] = "FAILED"
        rec["error"] = str(e)
        save_run_record(out, rec)
        raise e

    wall = time.time() - t0
    rec["wall_seconds"] = round(wall, 1)

    model.save(str(out / "final_model"))
    if isinstance(env, VecNormalize):
        env.save(str(out / "vec_normalize.pkl"))
        if (out / "best_model.zip").exists():
            env.save(str(out / "vec_normalize_best.pkl"))

    best_val = eval_cb.best_mean_reward
    if (out / "evaluations_resume.npz").exists():
        try:
            ev_res = np.load(out / "evaluations_resume.npz")
            res_best = float(np.max(ev_res["results"].mean(axis=1)))
            best_val = max(best_val, res_best)
        except Exception:
            pass
    elif (out / "evaluations.npz").exists():
        try:
            ev_data = np.load(out / "evaluations.npz")
            best_val = float(np.max(ev_data["results"].mean(axis=1)))
        except Exception:
            pass
    rec["best_validation_reward"] = best_val

    ep = [e["r"] for e in model.ep_info_buffer]
    rec["last_train_episode_reward_mean"] = float(np.mean(ep)) if ep else float("nan")
    rec["diagnostics"] = diag_cb.get_diagnostics()

    save_run_record(out, rec)
    fps = rec["timesteps_completed"] / max(wall, 1e-4)
    print(f"[STAGE 4 TRAIN COMPLETE] {run_id}: {rec['timesteps_completed']} steps in {wall:.1f}s ({fps:.1f} fps). Best val: {best_val:.2f}")
    return rec
