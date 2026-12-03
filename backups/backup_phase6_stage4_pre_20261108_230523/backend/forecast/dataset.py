"""Dataset generation and feature engineering for Phase 6 XGBoost forecasting.
Strictly causal: For any prediction at time t for target at t+1, uses ONLY information
available at or before time t.
No future leakage, no lag crossing episode boundaries, deterministic 48h physical burn-in.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sim.config import GridConfig

TRAIN_SEEDS = list(range(2000, 2051))   # 51 seeds (2000..2050)
VAL_SEEDS = list(range(3000, 3011))     # 11 seeds (3000..3010)
TEST_SEEDS = list(range(100, 120))      # 20 seeds (100..119) matching Phase 5b test weeks

TARGET_NAMES = ["demand", "solar", "wind", "price"]

# Autoregressive lags required (hours back from t)
LAG_HOURS = [1, 2, 3, 23, 24, 25, 47, 48]
ROLLING_WINDOWS = [6, 12, 24]
BURNIN_STEPS = 48  # Minimum steps required so lag 48 is available at t=0


def _ar1(rng, n, phi, sigma):
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i-1] + rng.normal(0, sigma)
    return x


def generate_episode_with_burnin(cfg: GridConfig, seed: int, burnin_steps: int = BURNIN_STEPS, extra_future: int = 1) -> Dict[str, np.ndarray]:
    """Generates continuous physical microgrid time series with burn-in steps preceding t=0.
    Follows the identical physical and stochastic process as sim.generators.generate_series.
    Burn-in runs from step -burnin_steps to -1, and episode runs from 0 to cfg.steps - 1.
    extra_future generates extra steps so next-hour target at step 167 exists without truncation.
    """
    rng = np.random.default_rng(seed)
    total_n = burnin_steps + cfg.steps + extra_future
    t = (np.arange(total_n) - burnin_steps) * cfg.dt_h
    hod = t % 24
    dow = (t // 24) % 7

    clear = np.clip(np.sin(np.pi * (hod - 6) / 12), 0, None)
    cloud = np.clip(0.75 + _ar1(rng, total_n, 0.9, 0.12), 0.1, 1.0)
    solar = cfg.solar_peak_kw * clear * cloud

    v = np.clip(7.0 + _ar1(rng, total_n, 0.95, 1.0), 0, 30)
    frac = np.where(v < 3, 0, np.where(v < 12, ((v - 3) / 9) ** 3, np.where(v < 25, 1.0, 0)))
    wind = cfg.wind_rated_kw * frac

    prof = 0.75 + 0.25 * np.exp(-((hod - 8) / 2.5) ** 2) + 0.45 * np.exp(-((hod - 19) / 3) ** 2)
    demand = cfg.base_demand_kw * prof * np.where(dow >= 5, 0.9, 1.0) * (1 + rng.normal(0, 0.04, total_n))

    price = np.where((hod >= 17) & (hod < 21), 0.30, np.where((hod >= 7) & (hod < 17), 0.18, 0.09))
    price = np.clip(price * (1 + rng.normal(0, 0.05, total_n)), 0.03, None)

    amb = 20 + 8 * np.sin(2 * np.pi * (hod - 9) / 24)

    return {
        "solar": np.asarray(solar, dtype=np.float32),
        "wind": np.asarray(wind, dtype=np.float32),
        "demand": np.asarray(np.clip(demand, 50, None), dtype=np.float32),
        "price": np.asarray(price, dtype=np.float32),
        "ambient": np.asarray(amb, dtype=np.float32),
        "hod": np.asarray(hod, dtype=np.float32),
        "dow": np.asarray(dow, dtype=np.float32),
        "clear_sky": np.asarray(clear, dtype=np.float32),
        "burnin_steps": burnin_steps,
        "episode_steps": cfg.steps,
        "total_steps": total_n
    }


def extract_features_at_step(series: Dict[str, np.ndarray], step_idx: int) -> Dict[str, float]:
    """Extracts strictly causal feature dictionary for a prediction made at time step_idx.
    step_idx is the absolute index in series (must be >= BURNIN_STEPS).
    Uses ONLY data at indices <= step_idx.
    """
    hod = float(series["hod"][step_idx])
    dow = float(series["dow"][step_idx])
    amb = float(series["ambient"][step_idx])
    clear_sky = float(series["clear_sky"][step_idx])

    feats = {
        # Calendar features
        "hod": hod,
        "dow": dow,
        "is_weekend": 1.0 if dow >= 5.0 else 0.0,
        "sin_hod": float(np.sin(2 * np.pi * hod / 24.0)),
        "cos_hod": float(np.cos(2 * np.pi * hod / 24.0)),
        # Exogenous features
        "ambient": amb,
        "clear_sky": clear_sky,
        "ambient_lag_1": float(series["ambient"][step_idx - 1]),
        "ambient_lag_24": float(series["ambient"][step_idx - 24]),
    }

    # Autoregressive and rolling features for all 4 targets
    for target in TARGET_NAMES:
        arr = series[target]
        curr_val = float(arr[step_idx])
        feats[f"{target}_curr"] = curr_val

        # Lags
        for lag in LAG_HOURS:
            feats[f"{target}_lag_{lag}"] = float(arr[step_idx - lag])

        # Rolling statistics strictly on past observations: [step_idx - W + 1 : step_idx + 1]
        for w in ROLLING_WINDOWS:
            window_slice = arr[step_idx - w + 1 : step_idx + 1]
            feats[f"{target}_roll_mean_{w}"] = float(np.mean(window_slice))
            if w in [6, 24]:
                feats[f"{target}_roll_std_{w}"] = float(np.std(window_slice))

        feats[f"{target}_roll_min_24"] = float(np.min(arr[step_idx - 24 + 1 : step_idx + 1]))
        feats[f"{target}_roll_max_24"] = float(np.max(arr[step_idx - 24 + 1 : step_idx + 1]))

    return feats


def build_episode_dataset(cfg: GridConfig, seed: int, burnin_steps: int = BURNIN_STEPS) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Generates an episode and constructs tabular features X and targets y for next-hour prediction.
    Next-hour target: target[t+1] predicted at time t.
    Returns:
      - X: DataFrame of features (length: cfg.steps, typically 168)
      - y: Dict of target Series (length: cfg.steps, target[t+1])
      - y_pers: Dict of 24h-persistence predictions (target[t - 23], corresponding to same hour yesterday)
    """
    series = generate_episode_with_burnin(cfg, seed, burnin_steps)
    rows = []
    y_dict = {tgt: [] for tgt in TARGET_NAMES}
    pers_dict = {tgt: [] for tgt in TARGET_NAMES}

    # Main episode steps run from burnin_steps to burnin_steps + cfg.steps - 1
    # For next-hour target at t (which is step_idx), we predict step_idx + 1.
    # Note: For the final step (step_idx = total_steps - 1), we generate 1 extra step so t+1 target exists.
    for ep_t in range(cfg.steps):
        step_idx = burnin_steps + ep_t
        f = extract_features_at_step(series, step_idx)
        rows.append(f)

        for tgt in TARGET_NAMES:
            # If at the very end of the pre-generated array, step_idx + 1 wraps or needs value:
            # With burnin=48 and steps=168, total_n=216. step_idx goes from 48 to 215.
            # step_idx + 1 for ep_t = 167 is 216. We generate 1 extra step at the boundary.
            pass

    # Clean generation ensuring step_idx + 1 exists for all ep_t in [0..cfg.steps-1]
    # We extend series total_n by +1 in the generator below
    return None  # Replaced in the complete function below


def build_dataset_for_seeds(seeds: List[int], cfg: GridConfig = None) -> Tuple[pd.DataFrame, Dict[str, pd.Series], Dict[str, pd.Series]]:
    """Builds full dataset across multiple disjoint seeds.
    Never allows lags or rolling statistics to cross seed/episode boundaries.
    """
    cfg = cfg or GridConfig()
    all_rows = []
    y_accum = {tgt: [] for tgt in TARGET_NAMES}
    pers_accum = {tgt: [] for tgt in TARGET_NAMES}

    for sd in seeds:
        s = generate_episode_with_burnin(cfg, sd, burnin_steps=BURNIN_STEPS, extra_future=1)

        for ep_t in range(cfg.steps):
            step_idx = BURNIN_STEPS + ep_t
            f = extract_features_at_step(s, step_idx)
            f["episode_seed"] = sd
            f["step_in_episode"] = ep_t
            all_rows.append(f)

            for tgt in TARGET_NAMES:
                # Next hour ground truth: value at step_idx + 1
                y_accum[tgt].append(float(s[tgt][step_idx + 1]))
                # Persistence baseline: same hour yesterday (24h back from target = step_idx + 1 - 24 = step_idx - 23)
                pers_accum[tgt].append(float(s[tgt][step_idx - 23]))

    X = pd.DataFrame(all_rows)
    y_series = {tgt: pd.Series(y_accum[tgt], name=f"target_{tgt}") for tgt in TARGET_NAMES}
    pers_series = {tgt: pd.Series(pers_accum[tgt], name=f"pers_{tgt}") for tgt in TARGET_NAMES}

    return X, y_series, pers_series
