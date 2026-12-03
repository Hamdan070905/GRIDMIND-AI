"""Tests for Phase 6 Stage 4: Controlled Comparative RL Evaluation and Benchmark Analysis."""
import pytest
import numpy as np
import pathlib
import json
import pandas as pd
from rl.env import GridMindEnv
from forecast.models import load_forecaster
from rl.stage4_experiment import make_stage4_train_env, make_stage4_val_env, make_eval_env
from rl.factory import TEST_SEEDS, VAL_SEEDS


def test_stage4_train_env_creation_and_obs_shape():
    forecaster = load_forecaster()
    venv = make_stage4_train_env(train_seed=41, n_envs=2, forecaster=forecaster, norm_obs=True)
    obs = venv.reset()
    assert obs.shape == (2, 14), f"Expected observation shape (2, 14), got {obs.shape}"
    actions = np.zeros((2, 2), dtype=np.float32)
    next_obs, rews, dones, infos = venv.step(actions)
    assert next_obs.shape == (2, 14)
    assert len(rews) == 2


def test_stage4_forecast_mode_and_telemetry():
    forecaster = load_forecaster()
    env = GridMindEnv(use_forecast=True, use_safety=True, forecast_mode="xgboost", forecaster=forecaster, seed=100)
    obs, info = env.reset(seed=100)
    assert env.forecast_mode == "xgboost"
    obs, r, te, tr, step_info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert "telemetry" in step_info
    telem = step_info["telemetry"]
    assert telem["forecast_mode"] == "xgboost"
    assert "predicted_demand_kw" in telem
    assert "predicted_renewable_kw" in telem
    assert "predicted_price" in telem


def test_stage4_eval_env_frozen_normalization(tmp_path):
    from stable_baselines3.common.vec_env import VecNormalize
    forecaster = load_forecaster()
    
    # Create and step a training env to accumulate non-trivial statistics
    train_env = make_stage4_train_env(train_seed=41, n_envs=1, forecaster=forecaster, norm_obs=True)
    train_env.reset()
    for _ in range(50):
        train_env.step(np.zeros((1, 2), dtype=np.float32))
    norm_save_path = tmp_path / "vec_normalize.pkl"
    train_env.save(str(norm_save_path))

    # Load in eval environment
    eval_venv = make_eval_env(forecast_mode="xgboost", use_forecast=True, use_safety=True,
                              norm_path=norm_save_path, seeds=[100], forecaster=forecaster)
    assert isinstance(eval_venv, VecNormalize)
    assert eval_venv.training is False
    
    # Verify statistics remain identical after stepping
    initial_mean = eval_venv.obs_rms.mean.copy()
    eval_venv.reset()
    for _ in range(50):
        eval_venv.step(np.zeros((1, 2), dtype=np.float32))
    assert np.allclose(initial_mean, eval_venv.obs_rms.mean), "Eval environment modified VecNormalize statistics!"


def test_stage4_disjoint_seeds():
    from rl.stage4_experiment import STAGE4_TRAIN_SEEDS
    # Training seeds 41, 42, 43 must be strictly disjoint from test seeds (100-119) and validation seeds (5000-5004)
    for s in STAGE4_TRAIN_SEEDS:
        assert s not in TEST_SEEDS
        assert s not in VAL_SEEDS


def test_stage4_deterministic_evaluation():
    forecaster = load_forecaster()
    env1 = GridMindEnv(use_forecast=True, use_safety=True, forecast_mode="xgboost", forecaster=forecaster, seed=100)
    env2 = GridMindEnv(use_forecast=True, use_safety=True, forecast_mode="xgboost", forecaster=forecaster, seed=100)
    o1, _ = env1.reset(seed=100)
    o2, _ = env2.reset(seed=100)
    assert np.allclose(o1, o2)
    for _ in range(24):
        a = np.array([0.5, -0.2], dtype=np.float32)
        o1, r1, _, _, _ = env1.step(a)
        o2, r2, _, _, _ = env2.step(a)
        assert np.allclose(o1, o2)
        assert np.isclose(r1, r2)
