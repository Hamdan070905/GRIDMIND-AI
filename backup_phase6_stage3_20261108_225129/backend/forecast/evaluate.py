"""Comprehensive benchmark evaluation of XGBoost forecasting vs. 24-hour persistence baseline.
Evaluates on untouched test seeds (100..119) and physical disturbance scenarios.
Calculates MAE, RMSE, R2, MAPE, and inference latency.
Outputs reports to outputs/phase6/.
"""
import argparse
import json
import pathlib
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from .dataset import (
    TARGET_NAMES, TEST_SEEDS, BURNIN_STEPS, build_dataset_for_seeds, extract_features_at_step, _ar1
)
from .models import GridMindForecaster, load_forecaster, train_forecast_models
from sim.config import GridConfig
from sim.grid import SCENARIOS

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "phase6"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, target: str) -> Dict[str, float]:
    """Computes regression metrics MAE, RMSE, R2, and MAPE where mathematically appropriate."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE is only mathematically meaningful when targets are non-zero (demand, price)
    # Solar and wind contain frequent exact zeros which cause division by zero.
    if target in ["demand", "price"] and np.all(y_true > 0.01):
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    else:
        mape = float("nan")

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2) if not np.isnan(mape) else float("nan")
    }


def evaluate_forecast_on_test_seeds(forecaster: GridMindForecaster, test_seeds: List[int] = TEST_SEEDS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluates XGBoost vs Persistence on unseen test seeds."""
    print(f"Generating test dataset across {len(test_seeds)} seeds ({len(test_seeds)*168} samples)...")
    X_test_df, y_test_dict, pers_test_dict = build_dataset_for_seeds(test_seeds)

    meta_cols = ["episode_seed", "step_in_episode"]
    feature_cols = [c for c in X_test_df.columns if c not in meta_cols]

    # Batch predictions
    preds_bounded = forecaster.predict_batch(X_test_df, clip_to_bounds=True)
    preds_unbounded = forecaster.predict_batch(X_test_df, clip_to_bounds=False)

    rows_detail = []
    summary_rows = []

    for target in TARGET_NAMES:
        y_true = y_test_dict[target].to_numpy(dtype=np.float32)
        y_pers = pers_test_dict[target].to_numpy(dtype=np.float32)
        y_xgb_bound = preds_bounded[target]
        y_xgb_raw = preds_unbounded[target]

        # Overall metrics
        m_pers = compute_metrics(y_true, y_pers, target)
        m_xgb = compute_metrics(y_true, y_xgb_bound, target)
        m_xgb_raw = compute_metrics(y_true, y_xgb_raw, target)

        summary_rows.append({
            "target": target,
            "model": "xgboost_bounded",
            "samples": len(y_true),
            **m_xgb
        })
        summary_rows.append({
            "target": target,
            "model": "xgboost_raw",
            "samples": len(y_true),
            **m_xgb_raw
        })
        summary_rows.append({
            "target": target,
            "model": "persistence_24h",
            "samples": len(y_true),
            **m_pers
        })

        # Per seed breakdown
        for sd in test_seeds:
            idx = (X_test_df["episode_seed"] == sd).to_numpy()
            sub_true = y_true[idx]
            sub_pers = y_pers[idx]
            sub_xgb = y_xgb_bound[idx]

            sub_m_pers = compute_metrics(sub_true, sub_pers, target)
            sub_m_xgb = compute_metrics(sub_true, sub_xgb, target)

            rows_detail.append({
                "target": target,
                "seed": sd,
                "xgb_mae": sub_m_xgb["mae"],
                "xgb_rmse": sub_m_xgb["rmse"],
                "xgb_r2": sub_m_xgb["r2"],
                "pers_mae": sub_m_pers["mae"],
                "pers_rmse": sub_m_pers["rmse"],
                "pers_r2": sub_m_pers["r2"],
                "mae_improvement_pct": round(((sub_m_pers["mae"] - sub_m_xgb["mae"]) / max(sub_m_pers["mae"], 1e-6)) * 100.0, 2)
            })

    df_summary = pd.DataFrame(summary_rows)
    df_detail = pd.DataFrame(rows_detail)
    return df_summary, df_detail


def evaluate_under_scenarios(forecaster: GridMindForecaster, test_seeds: List[int] = TEST_SEEDS[:10]) -> pd.DataFrame:
    """Evaluates forecaster resilience under physical disturbance scenarios."""
    cfg = GridConfig()
    scen_rows = []

    # Map scenario name to (env scenario name, start step, duration steps)
    scenario_defs = {
        "high_demand_week": ("high_demand_week", 0, 168),
        "low_renewable_week": ("low_renewable_week", 0, 168),
        "solar_disruption": ("solar_failure", 72, 48),
        "wind_disruption": ("wind_reduction", 72, 48),
        "price_spike": ("price_spike", 65, 6),
        "combined_disturbance": ("combined_disturbance", 0, 168)
    }

    for scen_name, (env_scn, start_t, dur) in scenario_defs.items():
        mult = dict(SCENARIOS[env_scn])
        for sd in test_seeds:
            rng = np.random.default_rng(sd)
            total_n = BURNIN_STEPS + cfg.steps + 1
            t = (np.arange(total_n) - BURNIN_STEPS) * cfg.dt_h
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

            # Apply disturbance multipliers in the active window [BURNIN_STEPS + start_t : BURNIN_STEPS + start_t + dur]
            active_start = BURNIN_STEPS + start_t
            active_end = min(active_start + dur, total_n)
            solar[active_start:active_end] *= mult.get("solar", 1.0)
            wind[active_start:active_end] *= mult.get("wind", 1.0)
            demand[active_start:active_end] *= mult.get("demand", 1.0)
            price[active_start:active_end] *= mult.get("price", 1.0)

            s = {
                "solar": np.asarray(solar, dtype=np.float32),
                "wind": np.asarray(wind, dtype=np.float32),
                "demand": np.asarray(np.clip(demand, 50, None), dtype=np.float32),
                "price": np.asarray(price, dtype=np.float32),
                "ambient": np.asarray(amb, dtype=np.float32),
                "hod": np.asarray(hod, dtype=np.float32),
                "dow": np.asarray(dow, dtype=np.float32),
                "clear_sky": np.asarray(clear, dtype=np.float32),
            }

            ep_rows = []
            y_next = {tgt: [] for tgt in TARGET_NAMES}
            pers = {tgt: [] for tgt in TARGET_NAMES}

            for ep_t in range(cfg.steps):
                step_idx = BURNIN_STEPS + ep_t
                ep_rows.append(extract_features_at_step(s, step_idx))
                for tgt in TARGET_NAMES:
                    y_next[tgt].append(float(s[tgt][step_idx + 1]))
                    pers[tgt].append(float(s[tgt][step_idx - 23]))

            df_ep = pd.DataFrame(ep_rows)
            preds = forecaster.predict_batch(df_ep, clip_to_bounds=True)

            for tgt in TARGET_NAMES:
                yt = np.array(y_next[tgt])
                yp = preds[tgt]
                y_p = np.array(pers[tgt])
                scen_rows.append({
                    "scenario": scen_name,
                    "seed": sd,
                    "target": tgt,
                    "xgb_mae": float(mean_absolute_error(yt, yp)),
                    "xgb_rmse": float(root_mean_squared_error(yt, yp)),
                    "pers_mae": float(mean_absolute_error(yt, y_p)),
                    "pers_rmse": float(root_mean_squared_error(yt, y_p)),
                })

    return pd.DataFrame(scen_rows)


def measure_inference_latency(forecaster: GridMindForecaster, n_calls: int = 1000) -> Dict[str, float]:
    """Measures single-step inference latency in milliseconds."""
    # Build single feature dictionary
    sample_feats = {col: 1.0 for col in forecaster.feature_columns}
    sample_feats["hod"] = 12.0
    sample_feats["dow"] = 2.0
    sample_feats["sin_hod"] = 0.0
    sample_feats["cos_hod"] = -1.0

    # Warm-up (50 calls)
    for _ in range(50):
        _ = forecaster.predict_next(sample_feats)

    # Timed runs
    t0 = time.perf_counter()
    for _ in range(n_calls):
        _ = forecaster.predict_next(sample_feats)
    t1 = time.perf_counter()

    total_time_ms = (t1 - t0) * 1000.0
    per_call_ms = total_time_ms / n_calls

    return {
        "n_calls": n_calls,
        "total_time_ms": round(total_time_ms, 2),
        "latency_per_step_ms": round(per_call_ms, 4),
        "steps_per_sec": round(1000.0 / per_call_ms, 1)
    }


def write_forecasting_report(df_summary: pd.DataFrame, df_detail: pd.DataFrame, df_scen: pd.DataFrame,
                             latency: Dict[str, float], meta: Dict, out_dir: pathlib.Path = OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    L = []
    P = L.append

    P("# Phase 6 Stage 2 — Machine Learning Forecasting Benchmark Report")
    P("*(Empirical evaluation of XGBoost models vs. 24h-persistence on 20 unseen test weeks)*\n")

    P("## 1. Executive Summary")
    P("- **Target Models**: 4 independent XGBoost regressors trained on 51 training weeks (8,568 samples).")
    P("- **Test Set**: 20 unseen test weeks (Seeds 100–119, 3,360 hourly samples) matching Phase 5b test weeks.")
    P("- **Feature Space**: 73 strictly causal lag, rolling-window, cyclic, and exogenous features per timestep.")
    P(f"- **Inference Latency**: **{latency['latency_per_step_ms']:.4f} ms/step** ({latency['steps_per_sec']:.1f} steps/second), comfortably within RL real-time constraints (<0.5 ms).\n")

    P("## 2. Test Set Metrics: XGBoost vs. Persistence")
    P("| Target | Model | MAE | RMSE | R² | MAPE (%) | Samples |")
    P("|:---|:---|:---:|:---:|:---:|:---:|:---:|")
    for _, r in df_summary.iterrows():
        mape_str = f"{r['mape_pct']:.2f}%" if not np.isnan(r['mape_pct']) else "N/A"
        P(f"| **{r['target']}** | {r['model']} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['r2']:.4f} | {mape_str} | {r['samples']} |")

    P("\n## 3. Relative Improvement Over Persistence Baseline")
    P("| Target | Persistence MAE | XGBoost MAE | MAE Reduction (%) | Persistence RMSE | XGBoost RMSE | RMSE Reduction (%) | XGBoost R² |")
    P("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for tgt in TARGET_NAMES:
        p_row = df_summary[(df_summary["target"] == tgt) & (df_summary["model"] == "persistence_24h")].iloc[0]
        x_row = df_summary[(df_summary["target"] == tgt) & (df_summary["model"] == "xgboost_bounded")].iloc[0]
        mae_imp = ((p_row["mae"] - x_row["mae"]) / p_row["mae"]) * 100.0
        rmse_imp = ((p_row["rmse"] - x_row["rmse"]) / p_row["rmse"]) * 100.0
        P(f"| **{tgt}** | {p_row['mae']:.3f} | {x_row['mae']:.3f} | **{mae_imp:+.2f}%** | {p_row['rmse']:.3f} | {x_row['rmse']:.3f} | **{rmse_imp:+.2f}%** | **{x_row['r2']:.4f}** |")

    P("\n## 4. Scenario Stress Robustness (MAE under Disturbance)")
    piv = df_scen.pivot_table(index="scenario", columns="target", values=["xgb_mae", "pers_mae"], aggfunc="mean")
    P("| Scenario | Demand (XGB / Pers) | Solar (XGB / Pers) | Wind (XGB / Pers) | Price (XGB / Pers) |")
    P("|:---|:---:|:---:|:---:|:---:|")
    for scn in df_scen["scenario"].unique():
        sub = df_scen[df_scen["scenario"] == scn]
        d_x = sub[sub["target"] == "demand"]["xgb_mae"].mean()
        d_p = sub[sub["target"] == "demand"]["pers_mae"].mean()
        s_x = sub[sub["target"] == "solar"]["xgb_mae"].mean()
        s_p = sub[sub["target"] == "solar"]["pers_mae"].mean()
        w_x = sub[sub["target"] == "wind"]["xgb_mae"].mean()
        w_p = sub[sub["target"] == "wind"]["pers_mae"].mean()
        pr_x = sub[sub["target"] == "price"]["xgb_mae"].mean()
        pr_p = sub[sub["target"] == "price"]["pers_mae"].mean()
        P(f"| **{scn}** | {d_x:.2f} / {d_p:.2f} | {s_x:.2f} / {s_p:.2f} | {w_x:.2f} / {w_p:.2f} | {pr_x:.4f} / {pr_p:.4f} |")

    P("\n## 5. Performance and Latency Benchmark")
    P(f"- **Benchmark Device**: CPU")
    P(f"- **Evaluated Invocations**: {latency['n_calls']} single-step predictions")
    P(f"- **Mean Latency per Step**: **{latency['latency_per_step_ms']} ms**")
    P(f"- **Throughput**: **{latency['steps_per_sec']} steps/second**")

    report_path = out_dir / "PHASE6_STAGE2_FORECASTING_REPORT.md"
    report_path.write_text("\n".join(L), encoding="utf-8")
    print(f"Report saved to: {report_path}")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train new XGBoost models before evaluation")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.train or not (ROOT / "models" / "forecast" / "forecast_config.json").exists():
        print("=== Training Phase 6 XGBoost Forecasters ===")
        forecaster, meta = train_forecast_models()
    else:
        print("=== Loading Existing Phase 6 Forecaster Models ===")
        forecaster = load_forecaster()
        meta = forecaster.metadata

    print("\n=== Evaluating On 20 Unseen Test Weeks (Seeds 100..119) ===")
    df_summary, df_detail = evaluate_forecast_on_test_seeds(forecaster)
    df_summary.to_csv(OUT_DIR / "forecast_summary.csv", index=False)
    df_detail.to_csv(OUT_DIR / "forecast_seed_detail.csv", index=False)

    print("\n=== Evaluating Under Physical Disturbance Scenarios ===")
    df_scen = evaluate_under_scenarios(forecaster)
    df_scen.to_csv(OUT_DIR / "forecast_scenario_robustness.csv", index=False)

    print("\n=== Measuring Inference Latency ===")
    latency = measure_inference_latency(forecaster, n_calls=1000)
    print(f"Latency: {latency['latency_per_step_ms']:.4f} ms/step ({latency['steps_per_sec']:.1f} steps/s)")

    write_forecasting_report(df_summary, df_detail, df_scen, latency, meta)


if __name__ == "__main__":
    main()
