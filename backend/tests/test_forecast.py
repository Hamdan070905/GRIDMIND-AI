import pytest
import numpy as np
import pandas as pd
import pathlib
import time
from sim.config import GridConfig
from forecast.dataset import (
    build_dataset_for_seeds, generate_episode_with_burnin, extract_features_at_step,
    TARGET_NAMES, LAG_HOURS, ROLLING_WINDOWS, BURNIN_STEPS
)
from forecast.models import GridMindForecaster, PHYSICAL_BOUNDS, DEFAULT_HYPERPARAMS
import xgboost as xgb


def test_dataset_dimensions_and_target_alignment():
    cfg = GridConfig()
    seeds = [2000, 2001]
    X, y, pers = build_dataset_for_seeds(seeds, cfg)

    # 2 seeds * 168 steps = 336 samples
    assert len(X) == 2 * 168
    for tgt in TARGET_NAMES:
        assert len(y[tgt]) == 2 * 168
        assert len(pers[tgt]) == 2 * 168

    # Verify target alignment: for t=0, target[t+1] is value at step 1
    series = generate_episode_with_burnin(cfg, 2000, BURNIN_STEPS)
    # The first sample in X belongs to seed 2000 at step 0 (which corresponds to step_idx=48)
    # Target t+1 must equal series[target][49]
    for tgt in TARGET_NAMES:
        expected_next = float(series[tgt][BURNIN_STEPS + 1])
        assert np.isclose(y[tgt].iloc[0], expected_next)


def test_no_future_leakage_in_features():
    cfg = GridConfig()
    series = generate_episode_with_burnin(cfg, 2005, BURNIN_STEPS)
    step_idx = BURNIN_STEPS + 10  # 10th step into the episode

    # Extract features with unmodified future
    feats1 = extract_features_at_step(series, step_idx)

    # Modify future values (step_idx + 1 onwards) drastically
    series_modified = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in series.items()}
    for tgt in TARGET_NAMES:
        series_modified[tgt][step_idx + 1:] = 99999.0

    feats2 = extract_features_at_step(series_modified, step_idx)

    # All features must be strictly identical regardless of future values
    for k in feats1:
        assert np.isclose(feats1[k], feats2[k]), f"Feature leakage detected in feature: {k}"


def test_burnin_and_lag_boundary_integrity():
    cfg = GridConfig()
    # At t=0 in the episode (absolute step_idx = 48), lag 48 must access index 0 (the first burn-in step)
    series = generate_episode_with_burnin(cfg, 2010, BURNIN_STEPS)
    feats_t0 = extract_features_at_step(series, BURNIN_STEPS)

    for tgt in TARGET_NAMES:
        expected_lag_48 = float(series[tgt][0])
        assert np.isclose(feats_t0[f"{tgt}_lag_48"], expected_lag_48)


def test_seed_isolation_no_lag_crossing():
    # Verify that multi-seed dataset construction resets lags for each new seed
    seeds = [2000, 2001]
    X, y, pers = build_dataset_for_seeds(seeds)

    # Row 0 is t=0 of seed 2000; Row 168 is t=0 of seed 2001
    row_0 = X.iloc[0]
    row_168 = X.iloc[168]

    assert row_0["episode_seed"] == 2000
    assert row_0["step_in_episode"] == 0
    assert row_168["episode_seed"] == 2001
    assert row_168["step_in_episode"] == 0

    # Lags for seed 2001 at t=0 must belong to seed 2001's burn-in, not seed 2000's final steps
    s2001 = generate_episode_with_burnin(GridConfig(), 2001, BURNIN_STEPS)
    for tgt in TARGET_NAMES:
        expected_lag_1 = float(s2001[tgt][BURNIN_STEPS - 1])
        assert np.isclose(row_168[f"{tgt}_lag_1"], expected_lag_1)


def test_forecaster_bounds_and_deterministic_inference():
    # Build dummy forecaster with bounded checks
    feature_cols = ["hod", "dow", "demand_curr", "solar_curr", "wind_curr", "price_curr"]
    dummy_models = {}
    for tgt in TARGET_NAMES:
        # Train minimal dummy model
        reg = xgb.XGBRegressor(n_estimators=5, max_depth=2)
        X_dummy = np.random.randn(20, len(feature_cols))
        y_dummy = np.random.uniform(10, 100, 20)
        reg.fit(X_dummy, y_dummy)
        dummy_models[tgt] = reg

    forecaster = GridMindForecaster(dummy_models, feature_cols)

    sample_dict = {col: 10.0 for col in feature_cols}
    pred1 = forecaster.predict_next(sample_dict)
    pred2 = forecaster.predict_next(sample_dict)

    # 1. Deterministic
    for tgt in TARGET_NAMES:
        assert np.isclose(pred1[tgt], pred2[tgt])

    # 2. Physical bounds respected
    for tgt, (low, high) in PHYSICAL_BOUNDS.items():
        assert low <= pred1[tgt] <= high, f"{tgt} prediction {pred1[tgt]} violated bounds ({low}, {high})"


def test_inference_latency_under_threshold():
    feature_cols = [f"feat_{i}" for i in range(70)]
    dummy_models = {}
    for tgt in TARGET_NAMES:
        reg = xgb.XGBRegressor(n_estimators=10, max_depth=3)
        reg.fit(np.random.randn(20, len(feature_cols)), np.random.uniform(10, 100, 20))
        dummy_models[tgt] = reg

    forecaster = GridMindForecaster(dummy_models, feature_cols)
    sample_dict = {col: 0.5 for col in feature_cols}

    # Warm-up
    for _ in range(10):
        _ = forecaster.predict_next(sample_dict)

    t0 = time.perf_counter()
    n_steps = 100
    for _ in range(n_steps):
        _ = forecaster.predict_next(sample_dict)
    t1 = time.perf_counter()

    latency_ms = ((t1 - t0) * 1000.0) / n_steps
    assert latency_ms < 5.0, f"Inference latency too slow: {latency_ms:.2f} ms"
