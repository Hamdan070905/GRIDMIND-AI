import pytest
import numpy as np
import pathlib
import json
from rl.env import GridMindEnv
from rl.factory import make_train_env, make_val_env, make_eval_env_from_norm, VARIANTS, VAL_SEEDS, TEST_SEEDS
from rl.train import train, PolicyCollapseDiagnosticsCallback
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3 import PPO

def test_vec_normalize_saving_and_loading(tmp_path):
    env = make_train_env("ppo_forecast_safe", 11, n_envs=2, norm_obs=True, norm_reward=False)
    assert isinstance(env, VecNormalize)
    obs = env.reset()
    for _ in range(20):
        obs, _, _, _ = env.step(np.array([env.action_space.sample() for _ in range(2)]))
    norm_path = tmp_path / "vec_normalize.pkl"
    env.save(str(norm_path))
    assert norm_path.exists()

    eval_env = make_eval_env_from_norm("ppo_forecast_safe", norm_path=norm_path, seeds=[5000])
    assert isinstance(eval_env, VecNormalize)
    assert eval_env.training is False
    assert eval_env.norm_reward is False
    assert np.allclose(eval_env.obs_rms.mean, env.obs_rms.mean)

def test_smoke_training_status_tracking(tmp_path):
    rec = train("ppo", timesteps=512, seed=11, n_envs=2, n_steps=128, batch_size=64,
                eval_freq=256, ckpt_freq=256, device="cpu", out_root=tmp_path, is_smoke=True)
    assert rec["status"] == "SMOKE_TEST"
    assert rec["timesteps_completed"] == 512
    rec_file = tmp_path / "ppo_ts11" / "run_record.json"
    assert rec_file.exists()
    saved = json.loads(rec_file.read_text(encoding="utf-8"))
    assert saved["status"] == "SMOKE_TEST"
    assert (tmp_path / "ppo_ts11" / "vec_normalize.pkl").exists()

def test_policy_collapse_diagnostics():
    cb = PolicyCollapseDiagnosticsCallback(check_freq=10)
    cb.locals = {"actions": np.array([[0.001, 0.0], [0.002, 0.0]])}
    cb.n_calls = 10
    cb._on_step()
    diag = cb.get_diagnostics()
    assert diag["inactive_battery_rate"] > 0.9
    assert diag["collapse_detected"] is True

def test_four_variants_initialization():
    for v in VARIANTS:
        train_env = make_train_env(v, 11, n_envs=2)
        val_env = make_val_env(v)
        assert train_env.num_envs == 2
        assert val_env.num_envs == 1

def test_checkpoint_resume_and_timesteps_continuation(tmp_path):
    # Phase 1: Train for 512 steps
    rec1 = train("ppo", timesteps=512, seed=11, n_envs=2, n_steps=128, batch_size=64,
                 eval_freq=256, ckpt_freq=256, device="cpu", out_root=tmp_path, is_smoke=True)
    assert rec1["timesteps_completed"] == 512
    ckpt_path = tmp_path / "ppo_ts11" / "ckpt_256_steps.zip"
    assert ckpt_path.exists()
    assert (tmp_path / "ppo_ts11" / "vec_normalize_256_steps.pkl").exists()

    # Phase 2: Resume from ckpt_256_steps up to target 768
    rec2 = train("ppo", timesteps=768, seed=11, n_envs=2, n_steps=128, batch_size=64,
                 eval_freq=256, ckpt_freq=256, device="cpu", out_root=tmp_path, is_smoke=True,
                 resume_from=str(ckpt_path))
    assert rec2["timesteps_completed"] == 768

def test_eval_env_never_updates_norm_statistics(tmp_path):
    train_env = make_train_env("ppo", 11, n_envs=2, norm_obs=True)
    train_env.reset()
    for _ in range(25):
        train_env.step(np.array([train_env.action_space.sample() for _ in range(2)]))
    norm_path = tmp_path / "test_norm.pkl"
    train_env.save(str(norm_path))

    eval_env = make_eval_env_from_norm("ppo", norm_path=norm_path, seeds=[5000])
    mean_before = eval_env.obs_rms.mean.copy()
    var_before = eval_env.obs_rms.var.copy()

    # Step eval env 50 times
    eval_env.reset()
    for _ in range(50):
        eval_env.step(np.array([eval_env.action_space.sample()]))

    # Confirm stats are completely unchanged
    assert np.array_equal(eval_env.obs_rms.mean, mean_before)
    assert np.array_equal(eval_env.obs_rms.var, var_before)
    assert eval_env.training is False

def test_evaluation_filtering_criteria():
    from rl.experiment import is_valid_completed_run

    # 1. 1,000,000-step COMPLETED run is accepted
    valid_rec = {
        "status": "COMPLETED",
        "timesteps_target": 1_000_000,
        "timesteps_completed": 1_000_000
    }
    assert is_valid_completed_run(valid_rec, min_budget=1_000_000) is True

    # 2. 100,000-step COMPLETED run is rejected when budget is 1M
    under_budget_rec = {
        "status": "COMPLETED",
        "timesteps_target": 100_000,
        "timesteps_completed": 100_000
    }
    assert is_valid_completed_run(under_budget_rec, min_budget=1_000_000) is False

    # 3. 1,000,000-step target with fewer completed steps is rejected
    incomplete_rec = {
        "status": "COMPLETED",
        "timesteps_target": 1_000_000,
        "timesteps_completed": 850_000
    }
    assert is_valid_completed_run(incomplete_rec, min_budget=1_000_000) is False

    # 4. Incomplete run statuses are rejected
    for bad_status in ["SMOKE_TEST", "INTERRUPTED", "FAILED", "RUNNING", "PENDING"]:
        rec = {
            "status": bad_status,
            "timesteps_target": 1_000_000,
            "timesteps_completed": 1_000_000
        }
        assert is_valid_completed_run(rec, min_budget=1_000_000) is False

    # 5. Historical 512-step contaminated run is rejected
    hist_rec = {
        "run_id": "ppo_forecast_safe_ts11",
        "timesteps": 512,
        "timesteps_completed": 512,
        "status": "COMPLETED"
    }
    assert is_valid_completed_run(hist_rec, min_budget=1_000_000) is False

def test_episode_summary_capture_wrapper():
    from rl.factory import EpisodeSummaryCaptureWrapper
    from stable_baselines3.common.vec_env import DummyVecEnv
    from rl.env import GridMindEnv
    import numpy as np

    raw = GridMindEnv(use_forecast=False, use_safety=False)
    wrapped = EpisodeSummaryCaptureWrapper(raw)
    venv = DummyVecEnv([lambda: wrapped])

    obs = venv.reset()
    captured_in_info = None
    for step in range(168):
        obs, rews, dones, infos = venv.step(np.array([[0.5, 0.0]]))
        if dones[0]:
            assert "episode_summary" in infos[0]
            captured_in_info = infos[0]["episode_summary"]

    assert captured_in_info is not None
    assert captured_in_info["cost_usd"] > 0
    assert captured_in_info["throughput_kwh"] > 0
    assert captured_in_info["terminal_soc"] is not None
    # Verify next episode automatic reset in DummyVecEnv did not wipe captured_in_info
    assert raw.stats["steps"] == 0  # raw_env was reset by DummyVecEnv
    assert captured_in_info["cost_usd"] > 0  # captured summary preserved the completed episode!



