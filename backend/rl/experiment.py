"""Phase 5b pipeline: smoke testing, training, evaluation, diagnostics, and reporting.
From backend/:
  python -m rl.experiment smoke [--timesteps 4096]      # 1 short run per variant into models/phase5b_smoke/
  python -m rl.experiment train [--timesteps 1000000]   # 4 variants x 3 training seeds (resumable) into models/phase5b/
  python -m rl.experiment evaluate                      # evaluate COMPLETED models on test seeds + scenarios
  python -m rl.experiment report                        # generate Markdown & CSV report in outputs/phase5b/
"""
import argparse, json, sys, pathlib, time
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController
from rl.factory import VARIANTS, TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, SCEN_SEEDS, make_eval_env_from_norm

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase5b"
MODELS = ROOT / "models" / "phase5b"
SMOKE_MODELS = ROOT / "models" / "phase5b_smoke"

SCENARIOS = {
    "high_demand_week": ("high_demand_week", 0, 168),
    "low_renewable_week": ("low_renewable_week", 0, 168),
    "solar_disruption": ("solar_failure", 72, 48),
    "wind_disruption": ("wind_reduction", 72, 48),
    "price_spike": ("price_spike", 65, 6),
    "battery_capacity_reduction": ("battery_capacity_reduction", 0, 168),
    "combined_disturbance": ("combined_disturbance", 0, 168)
}

METRICS = [
    "cost_usd", "import_cost_usd", "export_revenue_usd", "battery_degradation_usd", "terminal_soc_adj_usd",
    "unserved_kwh", "deferred_remaining_kwh", "self_consumption_kwh", "renewable_export_kwh",
    "renewable_curtailed_kwh", "renewable_utilization", "peak_import_kw", "throughput_kwh",
    "equivalent_full_cycles", "soc_min", "soc_max", "terminal_soc", "violation_rate",
    "intervention_rate", "reward"
]


def rollout(env, act_fn, seed, scenario=None):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        if scenario and env.t == scenario[1]:
            env.apply_scenario(scenario[0], scenario[2])
        obs, _, te, tr, _ = env.step(act_fn(obs, env))
        done = te or tr
    return env.summary()


def rollout_vec_norm(venv, act_fn, seed, scenario=None):
    """Rollout using VecNormalize-wrapped environment with frozen normalization stats.
    Retrieves the completed episode's summary from info['episode_summary'] captured
    BEFORE DummyVecEnv's automatic post-termination reset.
    Guarantees exact seed evaluation without double-reset desynchronization.
    """
    raw_env = venv.venv.envs[0].unwrapped if hasattr(venv, "venv") else venv.envs[0].unwrapped

    # Find SeedCycleWrapper in wrapper chain if present to set explicit seed cleanly
    curr = venv.venv.envs[0] if hasattr(venv, "venv") else venv.envs[0]
    while hasattr(curr, "env"):
        if hasattr(curr, "set_next_seed"):
            curr.set_next_seed(seed)
        curr = curr.env

    obs = venv.reset()
    # If no SeedCycleWrapper was present, ensure raw_env matches seed
    if raw_env.episode_seed != seed:
        raw_env.reset(seed=seed)
        obs = venv.reset()

    done = False
    captured_summary = None
    accumulated_reward = 0.0

    while not done:
        if scenario and raw_env.t == scenario[1]:
            raw_env.apply_scenario(scenario[0], scenario[2])
        action = act_fn(obs)
        obs, rews, dones, infos = venv.step(action)
        accumulated_reward += float(rews[0])
        done = dones[0]
        if done:
            info = infos[0]
            if "episode_summary" in info:
                captured_summary = dict(info["episode_summary"])
            elif "terminal_observation" in info and hasattr(raw_env, "last_summary") and raw_env.last_summary:
                captured_summary = dict(raw_env.last_summary)

    if captured_summary is None:
        captured_summary = raw_env.summary()

    return captured_summary


def is_valid_completed_run(rec: dict, min_budget: int = 1_000_000) -> bool:
    """Strict validation for completed research runs:
    1. status == 'COMPLETED'
    2. target_timesteps >= min_budget (default 1,000,000 for Phase 5b)
    3. timesteps_completed >= target_timesteps
    4. excludes SMOKE_TEST, INTERRUPTED, FAILED, RUNNING, PENDING
    """
    if not isinstance(rec, dict):
        return False
    if rec.get("status") != "COMPLETED":
        return False
    target = rec.get("timesteps_target", rec.get("timesteps", 0))
    completed = rec.get("timesteps_completed", 0)
    if target < min_budget:
        return False
    if completed < target:
        return False
    return True


def load_valid_models(device="cpu", models_dir=None, min_budget=1_000_000):
    """Loads only validated COMPLETED models meeting the experimental budget requirement."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.monitor import Monitor

    mdir = pathlib.Path(models_dir or MODELS)
    out = []
    for v in VARIANTS:
        for ts in TRAIN_SEEDS:
            d = mdir / f"{v}_ts{ts}"
            rec_path = d / "run_record.json"
            if not rec_path.exists():
                continue
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            if not is_valid_completed_run(rec, min_budget=min_budget):
                print(f"[EXCLUDE] Skipping invalid/incomplete/under-budget run {d.name} "
                      f"(status: {rec.get('status')}, target: {rec.get('timesteps_target')}, completed: {rec.get('timesteps_completed')})")
                continue

            p = d / "best_model.zip"
            norm_p = d / "vec_normalize_best.pkl"
            if not p.exists():
                p = d / "final_model.zip"
                norm_p = d / "vec_normalize.pkl"

            if p.exists():
                m = PPO.load(str(p), device=device)
                norm_path = norm_p if norm_p.exists() else None
                out.append((v, ts, m, norm_path, rec))
    return out


def evaluate_all(models, seeds=TEST_SEEDS, scen_seeds=SCEN_SEEDS, scenarios=SCENARIOS):
    """models: list of tuples:
       - 5-tuple: (variant, train_seed, sb3_model, norm_path, rec)
       - 3-tuple (backward compatible): (variant, train_seed, predict_fn)
    """
    rb = RuleBasedController()
    ctrls = [
        ("rule_based_shield", None, None, False, True, lambda o, e: rb.act(e)),
        ("rule_based_noshield", None, None, False, False, lambda o, e: rb.act(e))
    ]

    # Baseline rollouts
    rows = []
    for name, variant, ts, f, s, fn in ctrls:
        for sd in seeds:
            r = rollout(GridMindEnv(use_forecast=f, use_safety=s), fn, sd, None)
            rows.append(dict(controller=name, train_seed=ts, seed=sd, **r))

    sc = []
    for scn_name, scn_data in scenarios.items():
        for name, variant, ts, f, s, fn in ctrls:
            for sd in scen_seeds:
                r = rollout(GridMindEnv(use_forecast=f, use_safety=s), fn, sd, scn_data)
                sc.append(dict(scenario=scn_name, controller=name, train_seed=ts, seed=sd, **r))

    # PPO model rollouts
    for item in models:
        if len(item) == 5:
            v, ts, m, norm_path, rec = item
            act_fn = lambda obs, m=m: m.predict(obs, deterministic=True)[0]
        elif len(item) == 3:
            v, ts, act_fn = item
            norm_path = None
        else:
            raise ValueError(f"Unexpected model tuple length {len(item)}")

        c_name = v
        f, s = VARIANTS[v]

        for sd in seeds:
            if norm_path:
                venv = make_eval_env_from_norm(v, norm_path=norm_path, seeds=[sd])
                r = rollout_vec_norm(venv, act_fn, sd, None)
            else:
                r = rollout(GridMindEnv(use_forecast=f, use_safety=s), lambda o, e: act_fn(o), sd, None)
            rows.append(dict(controller=c_name, train_seed=ts, seed=sd, **r))

        for scn_name, scn_data in scenarios.items():
            for sd in scen_seeds:
                if norm_path:
                    venv = make_eval_env_from_norm(v, norm_path=norm_path, seeds=[sd])
                    r = rollout_vec_norm(venv, act_fn, sd, scn_data)
                else:
                    r = rollout(GridMindEnv(use_forecast=f, use_safety=s), lambda o, e: act_fn(o), sd, scn_data)
                sc.append(dict(scenario=scn_name, controller=c_name, train_seed=ts, seed=sd, **r))

    raw_df = pd.DataFrame(rows)
    scen_df = pd.DataFrame(sc)
    return raw_df, scen_df


def paired(df, a, b, metric):
    x = df[df.controller == a].groupby("seed")[metric].mean()
    y = df[df.controller == b].groupby("seed")[metric].mean()
    d = (x - y).dropna()
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except Exception:
        p = float("nan")
    return float(d.mean()), int((d < 0).sum()), len(d), p


def write_report(raw, sc, runs, out_dir=None):
    target_out = pathlib.Path(out_dir or OUT)
    L = []
    P = L.append
    ctr = list(raw.controller.unique())
    ppo = [c for c in ctr if c in VARIANTS]

    P("# Phase 5b PPO Training Improvement and Recovery Research Report\n")
    P("*(Auto-generated from empirical evaluation metrics; no fabricated values)*\n")
    P("## 1. Experimental Configuration & Safeguards")
    P(f"- **Data**: Synthetic weekly series (168 h, dt=1 h); plant physics specified in `sim/config.py`.")
    P(f"- **Disjoint Seed Partitioning**:")
    P(f"  - Training episodes: fresh random seeds drawn dynamically from `[1_000_000, 2^31)` per episode.")
    P(f"  - Fixed Training seeds: {TRAIN_SEEDS}")
    P(f"  - Validation seeds (checkpoint selection only): {VAL_SEEDS} (n={len(VAL_SEEDS)})")
    P(f"  - Test seeds (unseen final evaluation): {TEST_SEEDS[0]}-{TEST_SEEDS[-1]} (n={len(TEST_SEEDS)})")
    P(f"  - Scenario stress seeds: {SCEN_SEEDS[0]}-{SCEN_SEEDS[-1]} (n={len(SCEN_SEEDS)})")
    P(f"- **Normalization**: Observation normalization via `VecNormalize` (running statistics frozen during validation and test rollouts; no test-set data leakage).")
    P(f"- **Run Status & Contamination Safeguard**: Incomplete runs (such as earlier contaminated runs <50k steps) are strictly filtered out.")
    P(f"- **Policy Collapse Monitoring**: Diagnostics recorded action variance, battery inactivity (|a0| < 0.05), and saturation.")

    if len(runs) > 0:
        P("\n## 2. Completed Phase 5b Training Runs\n")
        cols = [c for c in ["run_id", "status", "timesteps_completed", "device", "wall_seconds", "best_validation_reward", "last_train_episode_reward_mean"] if c in runs.columns]
        P(runs[cols].to_markdown(index=False))

    P(f"\n## 3. Test Evaluation Summary (mean ± std across {len(TEST_SEEDS)} unseen test weeks)")
    P("| Controller | " + " | ".join(METRICS) + " |\n|" + "---|" * (len(METRICS) + 1))
    for c in ctr:
        g = raw[raw.controller == c]
        P(f"| {c} | " + " | ".join(f"{g[m].mean():.3f} ± {g[m].std():.3f}" for m in METRICS) + " |")

    P("\n### Spread Across Independent Training Seeds (Operating Cost in USD)")
    for c in ppo:
        sub = raw[raw.controller == c]
        if "train_seed" in sub.columns and sub["train_seed"].dropna().nunique() > 1:
            m = sub.groupby("train_seed").cost_usd.mean()
            P(f"- **{c}**: Per-seed cost means {[round(x, 2) for x in m.values]} (std: {m.std():.2f} USD)")

    P("\n## 4. Paired Comparisons (Versus Shielded Rule-Based Baseline)")
    P("| Comparison | Metric | Mean Diff | First Lower (Better) | Wilcoxon p |\n|---|---|---|---|---|")
    pairs = [(v, "rule_based_shield") for v in ppo] + [("rule_based_noshield", "rule_based_shield")]
    for a, b in pairs:
        for m in ["cost_usd", "unserved_kwh", "deferred_remaining_kwh", "peak_import_kw", "battery_degradation_usd", "violation_rate", "reward"]:
            d, w, n, p = paired(raw, a, b, m)
            P(f"| {a} vs {b} | {m} | {d:+.3f} | {w}/{n} | {p:.4f} |")

    P("\n## 5. Ablation Analysis")
    P("| Ablation Component | Comparison | Metric | Mean Diff | First Lower | Wilcoxon p |\n|---|---|---|---|---|---|")
    ablation_pairs = [
        ("Forecast Effect (No Shield)", "ppo_forecast", "ppo"),
        ("Forecast Effect (With Shield)", "ppo_forecast_safe", "ppo_safe"),
        ("Safety Shield Effect (No Forecast)", "ppo_safe", "ppo"),
        ("Safety Shield Effect (With Forecast)", "ppo_forecast_safe", "ppo_forecast")
    ]
    for lab, a, b in ablation_pairs:
        if a in ctr and b in ctr:
            for m in ["cost_usd", "unserved_kwh", "peak_import_kw", "violation_rate", "reward"]:
                d, w, n, p = paired(raw, a, b, m)
                P(f"| {lab} | {a} vs {b} | {m} | {d:+.3f} | {w}/{n} | {p:.4f} |")

    P("\n## 6. Scenario robustness (mean cost USD / unserved kWh / violation rate; n=%d weeks each)" % len(SCEN_SEEDS))
    P("| scenario | " + " | ".join(ctr) + " |\n|" + "---|" * (len(ctr) + 1))
    for k, g in sc.groupby("scenario"):
        P(f"| {k} | " + " | ".join(f"{g[g.controller==c].cost_usd.mean():.1f} / {g[g.controller==c].unserved_kwh.mean():.2f} / {g[g.controller==c].violation_rate.mean():.3f}" for c in ctr) + " |")

    P("\n## 7. Key Findings & Research Conclusions")
    safe_ctrls = [c for c in ctr if raw[raw.controller == c].violation_rate.max() == 0]
    if safe_ctrls:
        best_safe = min(safe_ctrls, key=lambda c: raw[raw.controller == c].cost_usd.mean())
        P(f"- **Lowest Cost Controller with Zero Safety Violations**: **{best_safe}** (${raw[raw.controller==best_safe].cost_usd.mean():.2f} USD).")

    for v in ppo:
        d, w, n, p = paired(raw, v, "rule_based_shield", "cost_usd")
        P(f"- **{v} vs rule_based_shield**: Cost diff = {d:+.2f} USD (lower cost on {w}/{n} test weeks, p={p:.4f})."
          + (" -> *Statistically significant cost improvement*" if d < 0 and p < 0.05 else " -> *No statistically significant cost advantage*"))

    P("\n## 8. Limitations & Methodology Transparency")
    P("Limitations\n- Synthetic data and a simplified plant; results do not transfer to real grids without validation.")
    P("- Evaluation is conducted purely on high-fidelity simulation and synthetic load/weather profiles.")
    P("- Observations use persistence forecasting; Phase 6 introduces real ML-based forecast models.")
    P("- Normalization stats were frozen during all test rollouts to prevent optimistic bias.")
    P("- Statistical unit of analysis: Evaluation rollouts on unseen test weeks for a single trained model are repeated measurements over test conditions; they are NOT treated as independent training seeds. Paired tests (e.g. Wilcoxon across test weeks) aggregate predictions per test seed across independent training seeds (11, 22, 33) to prevent pseudo-replication.")

    report_path = target_out / "PHASE5B_TRAINING_IMPROVEMENT_REPORT.md"
    report_path.write_text("\n".join(L), encoding="utf-8")
    # Also write PHASE5_CORRECTED_RESEARCH_REPORT.md for backwards compatibility with tests
    (target_out / "PHASE5_CORRECTED_RESEARCH_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return report_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "train", "evaluate", "report"])
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--min_budget", type=int, default=1_000_000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models_dir", type=str, default=None)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    if a.cmd == "smoke":
        from rl.train import train
        SMOKE_MODELS.mkdir(parents=True, exist_ok=True)
        print("=== Running Phase 5b Smoke Tests (4 Variants) ===")
        for v in VARIANTS:
            print(f"Smoke testing variant: {v}...")
            r = train(v, timesteps=a.timesteps or 1024, seed=11, device=a.device,
                      out_root=SMOKE_MODELS, eval_freq=512, ckpt_freq=512, is_smoke=True,
                      n_steps=256, batch_size=128)
            print(f"  -> [{r['status']}] {r['run_id']} finished in {r['wall_seconds']}s")
        print("Smoke tests completed successfully.")

    elif a.cmd == "train":
        from rl.train import train
        steps = a.timesteps or 1_000_000
        print(f"=== Starting Phase 5b Full Training ({steps} timesteps per run, device={a.device}) ===")
        for v in VARIANTS:
            for ts in TRAIN_SEEDS:
                target_dir = MODELS / f"{v}_ts{ts}"
                rec_file = target_dir / "run_record.json"
                if rec_file.exists():
                    try:
                        rec = json.loads(rec_file.read_text(encoding="utf-8"))
                        if rec.get("status") == "COMPLETED" and rec.get("timesteps_completed", 0) >= steps:
                            print(f"[SKIP] Run {v}_ts{ts} is already COMPLETED ({rec['timesteps_completed']} steps).")
                            continue
                    except Exception:
                        pass
                print(f"[START] Training {v} (seed {ts}) for {steps} steps on {a.device}...")
                r = train(v, timesteps=steps, seed=ts, device=a.device, out_root=MODELS,
                          eval_freq=20_000, ckpt_freq=100_000)
                print(f"  -> [{r['status']}] Completed in {r['wall_seconds']}s, best val reward: {r['best_validation_reward']:.2f}")

    elif a.cmd == "evaluate":
        models_to_eval = load_valid_models(a.device, a.models_dir, min_budget=a.min_budget)
        print(f"Found {len(models_to_eval)} validated completed models.")
        raw, sc = evaluate_all(models_to_eval)
        raw.to_csv(OUT / "evaluation_raw.csv", index=False)
        sc.to_csv(OUT / "scenario_robustness.csv", index=False)

        summary = raw.drop(columns=["seed", "train_seed"], errors="ignore").groupby("controller").agg(["mean", "std"])
        summary.to_csv(OUT / "evaluation_summary.csv")

        # Collect training runs
        recs = []
        mdir = pathlib.Path(a.models_dir or MODELS)
        for p in sorted(mdir.glob("*/run_record.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                recs.append(rec)
            except Exception:
                pass
        runs_df = pd.DataFrame(recs)
        if not runs_df.empty:
            runs_df.to_csv(OUT / "training_runs.csv", index=False)
            # Diagnostics CSV
            diag_rows = []
            for r in recs:
                if "diagnostics" in r and r["diagnostics"]:
                    diag_rows.append(dict(run_id=r["run_id"], variant=r["variant"], seed=r["train_seed"], **r["diagnostics"]))
            if diag_rows:
                pd.DataFrame(diag_rows).to_csv(OUT / "training_diagnostics.csv", index=False)

        print("Evaluation complete. CSVs written to:", OUT)

    elif a.cmd == "report":
        raw = pd.read_csv(OUT / "evaluation_raw.csv")
        sc = pd.read_csv(OUT / "scenario_robustness.csv")
        runs = pd.read_csv(OUT / "training_runs.csv") if (OUT / "training_runs.csv").exists() else pd.DataFrame()
        p = write_report(raw, sc, runs)
        print("Generated report:", p)


if __name__ == "__main__":
    main()
