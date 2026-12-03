import pytest
import numpy as np
import pathlib
import time
from rl.env import GridMindEnv
from sim.config import GridConfig
from forecast.models import load_forecaster


def test_legacy_persistence_mode_matches_baseline():
    # Legacy default mode: forecast_mode='persistence'
    env1 = GridMindEnv(use_forecast=True, seed=100)
    obs1, _ = env1.reset(seed=100)

    # Explicit persistence mode
    env2 = GridMindEnv(use_forecast=True, seed=100, forecast_mode="persistence")
    obs2, _ = env2.reset(seed=100)

    assert np.allclose(obs1, obs2)
    for _ in range(24):
        o1, _, _, _, info1 = env1.step([0.0, 0.0])
        o2, _, _, _, info2 = env2.step([0.0, 0.0])
        assert np.allclose(o1, o2)
        assert info1["telemetry"]["forecast_mode"] == "persistence"
        assert info2["telemetry"]["forecast_mode"] == "persistence"


def test_xgboost_forecast_mode_observation_shape_and_indices():
    forecaster = load_forecaster()
    env = GridMindEnv(use_forecast=True, seed=100, forecast_mode="xgboost", forecaster=forecaster)
    obs, _ = env.reset(seed=100)

    # 1. Observation shape must be exactly (14,)
    assert obs.shape == (14,)
    assert env.observation_space.shape == (14,)

    # 2. Step environment and inspect observation indices
    obs, rew, te, tr, info = env.step([0.0, 0.0])
    assert obs.shape == (14,)

    # Index 8: normalized demand forecast
    pred_dem = info["telemetry"]["predicted_demand_kw"]
    assert np.isclose(obs[8], pred_dem / 500.0)

    # Index 9: normalized renewable forecast (solar + wind) / 550.0
    pred_ren = info["telemetry"]["predicted_renewable_kw"]
    c = env.cfg
    assert np.isclose(obs[9], pred_ren / (c.solar_peak_kw + c.wind_rated_kw))

    # 3. Price forecast must NOT be present in observation
    # obs returned by step() is for time t=1; its price feature (index 5) is price[1] / 0.4
    next_actual_price = env.s["price"][1]
    assert np.isclose(obs[5], next_actual_price / 0.4)
    assert "predicted_price" in info["telemetry"]


def test_persistence_vs_xgboost_forecast_values_differ():
    forecaster = load_forecaster()
    env_pers = GridMindEnv(use_forecast=True, seed=100, forecast_mode="persistence")
    env_xgb = GridMindEnv(use_forecast=True, seed=100, forecast_mode="xgboost", forecaster=forecaster)

    obs_p, _ = env_pers.reset(seed=100)
    obs_x, _ = env_xgb.reset(seed=100)

    # Non-forecast fields must be identical (soc, temp, demand, solar, wind, price, sin, cos, prev_b, prev_f, avail, backlog)
    # Forecast fields: indices 8 and 9
    non_fc_indices = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]
    assert np.allclose(obs_p[non_fc_indices], obs_x[non_fc_indices])

    # Over 168 steps, XGBoost forecast values must differ from naive 24h persistence
    diffs_demand = []
    diffs_renew = []
    for _ in range(168):
        o_p, _, _, _, _ = env_pers.step([0.0, 0.0])
        o_x, _, _, _, _ = env_xgb.step([0.0, 0.0])
        diffs_demand.append(abs(o_p[8] - o_x[8]))
        diffs_renew.append(abs(o_p[9] - o_x[9]))

    assert np.mean(diffs_demand) > 0.005, "Demand forecast did not differ from persistence"
    assert np.mean(diffs_renew) > 0.010, "Renewable forecast did not differ from persistence"


def test_forecast_state_reset_and_seed_isolation():
    forecaster = load_forecaster()
    env = GridMindEnv(use_forecast=True, forecast_mode="xgboost", forecaster=forecaster)

    # Run seed 100
    env.reset(seed=100)
    preds_seed100 = dict(env._xgb_preds)

    # Run seed 101
    env.reset(seed=101)
    preds_seed101 = dict(env._xgb_preds)

    # Run seed 100 again - must reproduce identically
    env.reset(seed=100)
    preds_seed100_again = dict(env._xgb_preds)

    for tgt in ["demand", "solar", "wind", "price"]:
        assert np.allclose(preds_seed100[tgt], preds_seed100_again[tgt]), f"Seed 100 did not reproduce for {tgt}"
        assert not np.allclose(preds_seed100[tgt], preds_seed101[tgt]), f"Seed 100 and 101 shared state for {tgt}"


def test_safety_shield_unaffected_by_forecast_mode():
    forecaster = load_forecaster()
    env_safe_pers = GridMindEnv(use_forecast=True, use_safety=True, seed=105, forecast_mode="persistence")
    env_safe_xgb = GridMindEnv(use_forecast=True, use_safety=True, seed=105, forecast_mode="xgboost", forecaster=forecaster)

    env_safe_pers.reset(seed=105)
    env_safe_xgb.reset(seed=105)

    # Run aggressive charging that would trigger safety intervention
    for _ in range(50):
        _, _, _, _, i_pers = env_safe_pers.step([1.0, 0.0])
        _, _, _, _, i_xgb = env_safe_xgb.step([1.0, 0.0])
        assert i_pers["episode_stats"]["violations"] == 0
        assert i_xgb["episode_stats"]["violations"] == 0
