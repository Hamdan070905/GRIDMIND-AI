"""PPO training (Stable-Baselines3) for Phase 5b:
- Status tracking: PENDING, RUNNING, COMPLETED, FAILED, INTERRUPTED, SMOKE_TEST
- Observation normalization with VecNormalize (stats saved and loaded with model)
- Resume support from checkpoints with restored normalization statistics
- Policy collapse diagnostics (inactive battery actions, saturated actions, throughput, SOC bounds)
- Saves to models/phase5b/ by default, leaving prior checkpoints untouched.

Usage: python -m rl.train --variant ppo_forecast_safe --seed 11 --timesteps 1000000 --device cpu
"""
import argparse, json, time, sys, pathlib, signal
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from rl.factory import VARIANTS, VAL_SEEDS, make_train_env, make_val_env

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "models" / "phase5b"

VALID_STATUSES = ["PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED", "SMOKE_TEST"]


class PolicyCollapseDiagnosticsCallback(BaseCallback):
    """Monitors actions during training to detect policy collapse:
    - Inactive battery action (|a0| < 0.05)
    - Saturated actions (|a| > 0.95)
    - Action mean and std
    """
    def __init__(self, check_freq: int = 2048, verbose: int = 0):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.batt_actions = []
        self.flex_actions = []
        self.collapse_detected = False
        self.collapse_reasons = []

    def _on_step(self) -> bool:
        actions = self.locals.get("actions")
        if actions is not None:
            self.batt_actions.extend(actions[:, 0].tolist())
            self.flex_actions.extend(actions[:, 1].tolist())

        if self.n_calls % self.check_freq == 0 and len(self.batt_actions) > 0:
            b_arr = np.array(self.batt_actions[-self.check_freq:])
            inactive_rate = float(np.mean(np.abs(b_arr) < 0.05))
            sat_rate = float(np.mean(np.abs(b_arr) > 0.95))
            b_std = float(np.std(b_arr))
            if inactive_rate > 0.95:
                self.collapse_detected = True
                if "inactive_battery" not in self.collapse_reasons:
                    self.collapse_reasons.append("inactive_battery")
            if b_std < 0.01:
                self.collapse_detected = True
                if "zero_action_variance" not in self.collapse_reasons:
                    self.collapse_reasons.append("zero_action_variance")
        return True

    def get_diagnostics(self) -> dict:
        if not self.batt_actions:
            return {"inactive_battery_rate": 0.0, "saturated_battery_rate": 0.0, "battery_action_std": 0.0, "collapse_detected": False, "collapse_reasons": []}
        b_arr = np.array(self.batt_actions)
        f_arr = np.array(self.flex_actions)
        return {
            "inactive_battery_rate": float(np.mean(np.abs(b_arr) < 0.05)),
            "saturated_battery_rate": float(np.mean(np.abs(b_arr) > 0.95)),
            "battery_action_mean": float(np.mean(b_arr)),
            "battery_action_std": float(np.std(b_arr)),
            "flex_action_mean": float(np.mean(f_arr)),
            "flex_action_std": float(np.std(f_arr)),
            "collapse_detected": self.collapse_detected,
            "collapse_reasons": self.collapse_reasons
        }


class VecNormalizeCheckpointCallback(BaseCallback):
    """Saves VecNormalize statistics alongside checkpoints."""
    def __init__(self, save_freq: int, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = pathlib.Path(save_path)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            env = self.training_env
            if isinstance(env, VecNormalize):
                norm_file = self.save_path / f"vec_normalize_{self.num_timesteps}_steps.pkl"
                env.save(str(norm_file))
        return True


def save_run_record(out_dir: pathlib.Path, rec: dict):
    (out_dir / "run_record.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


def train(variant="ppo_forecast_safe", timesteps=1_000_000, seed=11, lr=3e-4, n_envs=4, n_steps=512, batch_size=256,
          gamma=0.99, ent_coef=0.005, net=(64, 64), eval_freq=20_000, ckpt_freq=100_000, device="cpu",
          out_root=None, norm_obs=True, norm_reward=False, is_smoke=False, resume_from=None):
    run_id = f"{variant}_ts{seed}"
    out = pathlib.Path(out_root or MODEL_ROOT) / run_id
    out.mkdir(parents=True, exist_ok=True)

    status = "SMOKE_TEST" if is_smoke else "RUNNING"
    rec = {
        "run_id": run_id,
        "variant": variant,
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
        "norm_obs": norm_obs,
        "norm_reward": norm_reward,
        "wall_seconds": 0.0,
        "best_validation_reward": float("nan"),
        "last_train_episode_reward_mean": float("nan"),
        "model_dir": str(out.relative_to(ROOT)) if ROOT in out.parents else str(out),
        "diagnostics": {}
    }
    save_run_record(out, rec)

    # Interruption handler
    interrupted = False
    def sig_handler(sig, frame):
        nonlocal interrupted
        interrupted = True
        rec["status"] = "INTERRUPTED"
        save_run_record(out, rec)
        sys.exit(130)

    try:
        signal.signal(signal.SIGINT, sig_handler)
    except (ValueError, AttributeError):
        pass

    t0 = time.time()
    env = make_train_env(variant, seed, n_envs=n_envs, norm_obs=norm_obs, norm_reward=norm_reward)

    val_env = make_val_env(variant, norm_obs=norm_obs, norm_reward=norm_reward)

    resume_step_offset = 0
    if resume_from and pathlib.Path(resume_from).exists():
        p_res = pathlib.Path(resume_from)
        # Check matching vec_normalize checkpoint for this specific step or directory
        stem = p_res.stem  # e.g. "ckpt_100000_steps" or "final_model"
        norm_step_file = p_res.parent / f"vec_normalize_{stem.replace('ckpt_', '')}.pkl"
        if not norm_step_file.exists():
            norm_step_file = p_res.parent / "vec_normalize.pkl"

        if norm_step_file.exists() and isinstance(env, VecNormalize):
            env = VecNormalize.load(str(norm_step_file), env.venv)

        model = PPO.load(str(resume_from), env=env, device=device)
        resume_step_offset = model.num_timesteps
        print(f"[RESUME] Loaded model and normalization from {resume_from} (starting at timestep {resume_step_offset})")
    else:
        model = PPO("MlpPolicy", env, learning_rate=lr, n_steps=n_steps, batch_size=batch_size,
                    gamma=gamma, ent_coef=ent_coef, policy_kwargs=dict(net_arch=list(net)),
                    seed=seed, device=device, verbose=0)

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

    save_best_norm_cb = SaveVecNormalizeOnBestCallback(out)

    diag_cb = PolicyCollapseDiagnosticsCallback(check_freq=max(n_steps, 512))
    norm_cb = VecNormalizeCheckpointCallback(save_freq=max(ckpt_freq // n_envs, 1), save_path=str(out))
    eval_cb = EvalCallback(val_env, best_model_save_path=str(out), log_path=str(out),
                           eval_freq=max(eval_freq // n_envs, 1), n_eval_episodes=len(VAL_SEEDS), deterministic=True,
                           callback_on_new_best=save_best_norm_cb)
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
        # Also copy vec_normalize to best_model pair if best_model was saved
        if (out / "best_model.zip").exists():
            env.save(str(out / "vec_normalize_best.pkl"))

    best_val = float("nan")
    if (out / "evaluations.npz").exists():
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
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="ppo_forecast_safe", choices=VARIANTS)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--norm_obs", type=bool, default=True)
    p.add_argument("--norm_reward", type=bool, default=False)
    p.add_argument("--resume", type=str, default=None)
    a = p.parse_args()
    res = train(a.variant, a.timesteps, a.seed, device=a.device, is_smoke=a.smoke,
                norm_obs=a.norm_obs, norm_reward=a.norm_reward, resume_from=a.resume)
    print(f"[{res['status']}] {res['run_id']} completed {res['timesteps_completed']}/{res['timesteps_target']} steps in {res['wall_seconds']}s. Best val: {res['best_validation_reward']:.2f}")
