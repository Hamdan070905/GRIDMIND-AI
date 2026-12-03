"""Evaluation and Analysis engine for Stage 4 comparative benchmark:
- Experiment A: ppo_safe (persistence)
- Experiment B: ppo_safe (xgboost diagnostic)
- Experiment C: ppo_xgboost_safe (xgboost)
- Experiment D: rule_based (persistence)
"""
import json, pathlib, sys, time
import numpy as np, pandas as pd
from scipy import stats
from typing import Dict, List, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController
from rl.factory import TEST_SEEDS, SCEN_SEEDS
from rl.experiment import SCENARIOS, METRICS, rollout_vec_norm
from forecast.models import load_forecaster
from stable_baselines3 import PPO

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS_P5B = ROOT / "models" / "phase5b"
MODELS_S4 = ROOT / "models" / "phase6_stage4"
OUT_S4 = ROOT / "outputs" / "phase6_stage4"


def evaluate_stage4_all():
    forecaster = load_forecaster()
    OUT_S4.mkdir(parents=True, exist_ok=True)
    raw_rows = []

    # 1. Rule-based baseline (Experiment D)
    print("\n[EVAL] Running Experiment D: Rule-Based Controller (Persistence)...")
    rb = RuleBasedController()
    env_rb = GridMindEnv(use_forecast=True, use_safety=True, forecast_mode="persistence")
    for s in TEST_SEEDS:
        obs, _ = env_rb.reset(seed=s)
        done = False
        while not done:
            action = rb.act(obs, env_rb)
            obs, _, te, tr, _ = env_rb.step(action)
            done = te or tr
        summary = env_rb.summary()
        row = dict(
            experiment="Exp_D_RuleBased",
            model_id="rule_based_shield",
            controller_type="Rule-Based",
            forecast_mode="persistence",
            train_seed="none",
            test_seed=s,
            scenario="none",
            **{m: summary.get(m, 0.0) for m in METRICS}
        )
        raw_rows.append(row)

    # 2. Experiment A & B: Phase 5b ppo_safe models (ts11, ts22, ts33)
    p5b_seeds = [11, 22, 33]
    for s_seed in p5b_seeds:
        m_dir = MODELS_P5B / f"ppo_safe_ts{s_seed}"
        model_path = m_dir / "best_model.zip"
        if not model_path.exists():
            model_path = m_dir / "final_model.zip"
        norm_path = m_dir / "vec_normalize_best.pkl"
        if not norm_path.exists():
            norm_path = m_dir / "vec_normalize.pkl"

        print(f"\n[EVAL] Loading Phase 5b ppo_safe_ts{s_seed} from {model_path}...")
        model = PPO.load(str(model_path), device="cpu")

        # Experiment A: Persistence mode
        from rl.stage4_experiment import make_eval_env
        venv_a = make_eval_env(forecast_mode="persistence", use_forecast=False, use_safety=True,
                               norm_path=norm_path, seeds=TEST_SEEDS, forecaster=forecaster)
        for s in TEST_SEEDS:
            summary = rollout_vec_norm(venv_a, lambda o: model.predict(o, deterministic=True)[0], s)
            row = dict(
                experiment="Exp_A_PPO_Safe_Persistence",
                model_id=f"ppo_safe_ts{s_seed}",
                controller_type="PPO_Safe_Persistence",
                forecast_mode="persistence",
                train_seed=s_seed,
                test_seed=s,
                scenario="none",
                **{m: summary.get(m, 0.0) for m in METRICS}
            )
            raw_rows.append(row)

        # Experiment B: XGBoost Diagnostic mode (using identical weights and norm)
        venv_b = make_eval_env(forecast_mode="xgboost", use_forecast=True, use_safety=True,
                               norm_path=norm_path, seeds=TEST_SEEDS, forecaster=forecaster)
        for s in TEST_SEEDS:
            summary = rollout_vec_norm(venv_b, lambda o: model.predict(o, deterministic=True)[0], s)
            row = dict(
                experiment="Exp_B_PPO_Safe_XGB_Diag",
                model_id=f"ppo_safe_ts{s_seed}_diag_xgb",
                controller_type="PPO_Safe_XGB_Diagnostic",
                forecast_mode="xgboost",
                train_seed=s_seed,
                test_seed=s,
                scenario="none",
                **{m: summary.get(m, 0.0) for m in METRICS}
            )
            raw_rows.append(row)

    # 3. Experiment C: Newly trained ppo_xgboost_safe models (ts41, ts42, ts43)
    s4_seeds = [41, 42, 43]
    for s_seed in s4_seeds:
        m_dir = MODELS_S4 / f"ppo_xgboost_safe_ts{s_seed}"
        model_path = m_dir / "final_model.zip"
        norm_path = m_dir / "vec_normalize.pkl"

        if not model_path.exists():
            raise FileNotFoundError(f"Required Stage 4 final model missing: {model_path}")
        if not norm_path.exists():
            raise FileNotFoundError(f"Required Stage 4 matching normalization file missing: {norm_path}")

        print(f"\n[EVAL] Loading Stage 4 ppo_xgboost_safe_ts{s_seed} final model from {model_path}...")
        try:
            model = PPO.load(str(model_path), device="cpu")
        except Exception as e:
            raise RuntimeError(f"Failed to load Stage 4 model from {model_path}: {e}")

        venv_c = make_eval_env(forecast_mode="xgboost", use_forecast=True, use_safety=True,
                               norm_path=norm_path, seeds=TEST_SEEDS, forecaster=forecaster)
        for s in TEST_SEEDS:
            summary = rollout_vec_norm(venv_c, lambda o: model.predict(o, deterministic=True)[0], s)
            row = dict(
                experiment="Exp_C_PPO_XGBoost_Safe",
                model_id=f"ppo_xgboost_safe_ts{s_seed}",
                controller_type="PPO_XGBoost_Safe",
                forecast_mode="xgboost",
                train_seed=s_seed,
                test_seed=s,
                scenario="none",
                **{m: summary.get(m, 0.0) for m in METRICS}
            )
            raw_rows.append(row)

    # Save raw evaluation results
    df_raw = pd.DataFrame(raw_rows)
    raw_path = OUT_S4 / "evaluation_raw.csv"
    df_raw.to_csv(raw_path, index=False)
    print(f"\n[EVAL] Saved {len(df_raw)} raw test episodes to {raw_path}")

    # Build evaluation_summary.csv
    summary_cols = ["cost_usd", "unserved_kwh", "renewable_utilization", "violation_rate", "intervention_rate", "reward", "peak_import_kw", "battery_degradation_usd"]
    summary_rows = []
    for (exp, ctrl), group in df_raw.groupby(["experiment", "controller_type"]):
        row = {"experiment": exp, "controller_type": ctrl, "episodes": len(group)}
        for c in summary_cols:
            row[f"{c}_mean"] = float(group[c].mean())
            row[f"{c}_std"] = float(group[c].std())
            row[f"{c}_median"] = float(group[c].median())
            row[f"{c}_min"] = float(group[c].min())
            row[f"{c}_max"] = float(group[c].max())
        summary_rows.append(row)
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUT_S4 / "evaluation_summary.csv", index=False)
    print(f"[EVAL] Saved evaluation summary to {OUT_S4 / 'evaluation_summary.csv'}")

    # Build Paired Comparison (Experiment A vs Experiment C vs Experiment D)
    run_paired_comparisons(df_raw)

    # Run Stress & Robustness Tests
    run_stress_tests(forecaster)


def run_paired_comparisons(df_raw: pd.DataFrame):
    """Computes paired differences across identical test seeds."""
    print("\n[ANALYSIS] Computing paired statistical comparisons...")
    # Group by (controller_type, test_seed)
    seed_means = df_raw.groupby(["controller_type", "test_seed"]).mean(numeric_only=True).reset_index()

    p5b_safe = seed_means[seed_means["controller_type"] == "PPO_Safe_Persistence"].sort_values("test_seed")
    p6_xgb = seed_means[seed_means["controller_type"] == "PPO_XGBoost_Safe"].sort_values("test_seed")
    p5b_diag = seed_means[seed_means["controller_type"] == "PPO_Safe_XGB_Diagnostic"].sort_values("test_seed")
    rb = seed_means[seed_means["controller_type"] == "Rule-Based"].sort_values("test_seed")

    paired_rows = []
    for s in TEST_SEEDS:
        c_p5b = float(p5b_safe[p5b_safe["test_seed"] == s]["cost_usd"].values[0])
        c_xgb = float(p6_xgb[p6_xgb["test_seed"] == s]["cost_usd"].values[0])
        c_diag = float(p5b_diag[p5b_diag["test_seed"] == s]["cost_usd"].values[0])
        c_rb = float(rb[rb["test_seed"] == s]["cost_usd"].values[0])

        u_p5b = float(p5b_safe[p5b_safe["test_seed"] == s]["renewable_utilization"].values[0])
        u_xgb = float(p6_xgb[p6_xgb["test_seed"] == s]["renewable_utilization"].values[0])

        paired_rows.append({
            "test_seed": s,
            "cost_p5b_safe": c_p5b,
            "cost_xgb_safe": c_xgb,
            "cost_diag_xgb": c_diag,
            "cost_rule_based": c_rb,
            "diff_xgb_minus_p5b": c_xgb - c_p5b,
            "pct_diff_xgb_vs_p5b": (c_xgb - c_p5b) / c_p5b * 100.0,
            "diff_xgb_minus_rb": c_xgb - c_rb,
            "pct_diff_xgb_vs_rb": (c_xgb - c_rb) / c_rb * 100.0,
            "util_p5b_safe": u_p5b,
            "util_xgb_safe": u_xgb,
            "diff_util": u_xgb - u_p5b
        })

    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(OUT_S4 / "paired_comparison.csv", index=False)
    print(f"[ANALYSIS] Saved paired comparison table to {OUT_S4 / 'paired_comparison.csv'}")

    # Perform statistical tests
    diff_costs = df_paired["diff_xgb_minus_p5b"].to_numpy()
    t_stat, p_val = stats.ttest_1samp(diff_costs, 0.0)
    w_stat, w_pval = stats.wilcoxon(diff_costs)
    
    xgb_wins = int((diff_costs < -0.01).sum())
    p5b_wins = int((diff_costs > 0.01).sum())
    ties = int((np.abs(diff_costs) <= 0.01).sum())

    mean_diff = float(np.mean(diff_costs))
    std_diff = float(np.std(diff_costs, ddof=1))
    ci95_low = mean_diff - 1.96 * (std_diff / np.sqrt(len(diff_costs)))
    ci95_high = mean_diff + 1.96 * (std_diff / np.sqrt(len(diff_costs)))
    cohen_d = mean_diff / std_diff if std_diff > 1e-6 else 0.0

    stat_summary = {
        "n_test_weeks": len(TEST_SEEDS),
        "mean_diff_cost_usd": mean_diff,
        "std_diff_cost_usd": std_diff,
        "ci95_cost_usd": [ci95_low, ci95_high],
        "t_statistic": float(t_stat),
        "p_value_parametric": float(p_val),
        "wilcoxon_statistic": float(w_stat),
        "wilcoxon_p_value": float(w_pval),
        "cohen_d": float(cohen_d),
        "xgb_wins": xgb_wins,
        "p5b_wins": p5b_wins,
        "ties": ties
    }
    with open(OUT_S4 / "statistical_analysis.json", "w") as f:
        json.dump(stat_summary, f, indent=2)
    print(f"[ANALYSIS] Saved statistical analysis to {OUT_S4 / 'statistical_analysis.json'}")


def run_stress_tests(forecaster):
    """Evaluates controllers across the 7 disturbance scenarios on seeds 100-109."""
    print("\n[STRESS] Running Robustness & Disturbance Scenarios...")
    from rl.stage4_experiment import make_eval_env
    stress_rows = []

    # 1. Rule-Based
    rb = RuleBasedController()
    env_rb = GridMindEnv(use_forecast=True, use_safety=True, forecast_mode="persistence")
    for scen_name, scen_tuple in SCENARIOS.items():
        for s in SCEN_SEEDS:
            obs, _ = env_rb.reset(seed=s)
            done = False
            while not done:
                if env_rb.t == scen_tuple[1]:
                    env_rb.apply_scenario(scen_tuple[0], scen_tuple[2])
                action = rb.act(obs, env_rb)
                obs, _, te, tr, _ = env_rb.step(action)
                done = te or tr
            summary = env_rb.summary()
            stress_rows.append(dict(
                controller="Rule-Based",
                model_id="rule_based",
                scenario=scen_name,
                test_seed=s,
                **{m: summary.get(m, 0.0) for m in METRICS}
            ))

    # 2. Phase 5b ppo_safe_ts11 (Representative best persistence model)
    p5b_dir = MODELS_P5B / "ppo_safe_ts11"
    model_p5b = PPO.load(str(p5b_dir / "best_model.zip"), device="cpu")
    venv_p5b = make_eval_env(forecast_mode="persistence", use_forecast=False, use_safety=True,
                             norm_path=p5b_dir / "vec_normalize_best.pkl", seeds=SCEN_SEEDS, forecaster=forecaster)
    for scen_name, scen_tuple in SCENARIOS.items():
        for s in SCEN_SEEDS:
            summary = rollout_vec_norm(venv_p5b, lambda o: model_p5b.predict(o, deterministic=True)[0], s, scenario=scen_tuple)
            stress_rows.append(dict(
                controller="PPO_Safe_Persistence",
                model_id="ppo_safe_ts11",
                scenario=scen_name,
                test_seed=s,
                **{m: summary.get(m, 0.0) for m in METRICS}
            ))

    # 3. Stage 4 ppo_xgboost_safe_ts41 (Representative forecast-aware final model)
    s4_dir = MODELS_S4 / "ppo_xgboost_safe_ts41"
    m_path = s4_dir / "final_model.zip"
    n_path = s4_dir / "vec_normalize.pkl"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing Stage 4 final model for stress test: {m_path}")
    if not n_path.exists():
        raise FileNotFoundError(f"Missing Stage 4 normalizer for stress test: {n_path}")
    model_s4 = PPO.load(str(m_path), device="cpu")
    venv_s4 = make_eval_env(forecast_mode="xgboost", use_forecast=True, use_safety=True,
                            norm_path=n_path, seeds=SCEN_SEEDS, forecaster=forecaster)
    for scen_name, scen_tuple in SCENARIOS.items():
        for s in SCEN_SEEDS:
            summary = rollout_vec_norm(venv_s4, lambda o: model_s4.predict(o, deterministic=True)[0], s, scenario=scen_tuple)
            stress_rows.append(dict(
                controller="PPO_XGBoost_Safe",
                model_id="ppo_xgboost_safe_ts41",
                scenario=scen_name,
                test_seed=s,
                **{m: summary.get(m, 0.0) for m in METRICS}
            ))

    df_stress = pd.DataFrame(stress_rows)
    stress_path = OUT_S4 / "stress_test_results.csv"
    df_stress.to_csv(stress_path, index=False)
    print(f"[STRESS] Saved disturbance results to {stress_path}")


if __name__ == "__main__":
    evaluate_stage4_all()
