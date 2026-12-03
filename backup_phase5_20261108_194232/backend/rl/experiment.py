"""Corrected Phase 5 pipeline. From backend/:
  python -m rl.experiment smoke [--timesteps 4096]      # 1 short run per variant (separate dir, not used in results)
  python -m rl.experiment train [--timesteps 200000]    # 4 variants x 3 training seeds (resumable)
  python -m rl.experiment evaluate                      # test seeds + scenarios -> CSVs
  python -m rl.experiment report                        # markdown report from the CSVs (numbers computed, none typed by hand)"""
import argparse, json, sys, pathlib, time
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController
from rl.factory import VARIANTS, TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, SCEN_SEEDS
ROOT = pathlib.Path(__file__).resolve().parents[2]; OUT = ROOT/"outputs"/"phase5_corrected"; MODELS = ROOT/"models"/"phase5_corrected"
# scenario -> (env scenario name, start step, duration steps)
SCENARIOS = {"high_demand_week": ("high_demand_week", 0, 168), "low_renewable_week": ("low_renewable_week", 0, 168),
             "solar_disruption": ("solar_failure", 72, 48), "wind_disruption": ("wind_reduction", 72, 48), "price_spike": ("price_spike", 65, 6),
             "battery_capacity_reduction": ("battery_capacity_reduction", 0, 168), "combined_disturbance": ("combined_disturbance", 0, 168)}
METRICS = ["cost_usd", "import_cost_usd", "export_revenue_usd", "unserved_kwh", "deferred_remaining_kwh", "self_consumption_kwh", "renewable_export_kwh",
           "renewable_curtailed_kwh", "renewable_utilization", "peak_import_kw", "battery_degradation_usd", "throughput_kwh", "equivalent_full_cycles",
           "soc_min", "soc_max", "terminal_soc", "violation_rate", "intervention_rate", "reward"]

def rollout(env, act_fn, seed, scenario=None):
    obs, _ = env.reset(seed=seed); done = False
    while not done:
        if scenario and env.t == scenario[1]: env.apply_scenario(scenario[0], scenario[2])
        obs, _, te, tr, _ = env.step(act_fn(obs, env)); done = te or tr
    return env.summary()

def evaluate_all(models, seeds=TEST_SEEDS, scen_seeds=SCEN_SEEDS, scenarios=SCENARIOS):
    """models: list of (variant, train_seed, predict_fn(obs)->action). Returns (raw_df, scen_df)."""
    rb = RuleBasedController(); ctrls = [("rule_based_shield", None, None, False, True, lambda o, e: rb.act(e)),
                                         ("rule_based_noshield", None, None, False, False, lambda o, e: rb.act(e))]
    for v, ts, fn in models: ctrls.append((v, v, ts, *VARIANTS[v], (lambda o, e, fn=fn: fn(o))))
    def run(scn, sds):
        rows = []
        for name, variant, ts, f, s, fn in ctrls:
            for sd in sds:
                r = rollout(GridMindEnv(use_forecast=f, use_safety=s), fn, sd, scn); rows.append(dict(controller=name, train_seed=ts, seed=sd, **r))
        return rows
    raw = pd.DataFrame(run(None, seeds)); sc = []
    for k, v in scenarios.items():
        d = pd.DataFrame(run(v, scen_seeds)); d.insert(0, "scenario", k); sc.append(d)
    return raw, pd.concat(sc, ignore_index=True)

def load_models(device="cpu"):
    from stable_baselines3 import PPO
    out = []
    for v in VARIANTS:
        for ts in TRAIN_SEEDS:
            d = MODELS/f"{v}_ts{ts}"; p = d/"best_model.zip"
            if not p.exists(): p = d/"final_model.zip"
            if p.exists():
                m = PPO.load(str(p), device=device); out.append((v, ts, (lambda o, m=m: m.predict(o, deterministic=True)[0])))
    return out

def paired(df, a, b, metric):
    """Per-test-seed means (averaged over training seeds) of controller a minus b; Wilcoxon signed-rank."""
    x = df[df.controller == a].groupby("seed")[metric].mean(); y = df[df.controller == b].groupby("seed")[metric].mean(); d = (x-y).dropna()
    try:
        from scipy.stats import wilcoxon; p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except Exception: p = float("nan")
    return float(d.mean()), int((d < 0).sum()), len(d), p

def write_report(raw, sc, runs):
    L = []; P = L.append; ctr = list(raw.controller.unique()); ppo = [c for c in ctr if c in VARIANTS]
    P("# Phase 5 corrected research report (auto-generated from CSVs; no hand-entered numbers)\n")
    P("## 1. Experimental configuration")
    P(f"- Data: SYNTHETIC weekly (168 h, dt=1 h) series; simulation only, no real-world deployment. Defaults in `sim/config.py` (degradation cost derived from ASSUMED capex $250/kWh, 4000 cycles, DoD 0.8).")
    P(f"- Training seeds {TRAIN_SEEDS} (training weeks drawn fresh each episode from [1e6, 2^31)); validation seeds {VAL_SEEDS} (best checkpoint chosen on mean reward over these 5 weeks); test seeds {TEST_SEEDS[0]}-{TEST_SEEDS[-1]} (n={len(TEST_SEEDS)}); scenario seeds {SCEN_SEEDS[0]}-{SCEN_SEEDS[-1]}.")
    P("- Variants: ppo (no forecast, no optional shield), ppo_forecast, ppo_safe, ppo_forecast_safe. Mandatory protection (power limit, BMS SOC 5-95%, thermal trip 55C) is ALWAYS on; the optional shield adds the 10-90% SOC window, 45C limit and grid-limit checks.")
    P("- Forecast = same-hour-yesterday persistence (past data only), NOT XGBoost (Phase 6).")
    P("- Violation = SOC outside 10-90% or temperature >45C after a step. Terminal SOC is valued at mean episode price x discharge efficiency; deferred load left at the end is penalised at the unserved-energy weight.")
    if len(runs): P("\n## 2. Training runs\n"+runs[["run_id", "timesteps", "device", "wall_seconds", "best_validation_reward", "last_train_episode_reward_mean"]].to_markdown(index=False))
    P(f"\n## 3. Test results (mean ± std over all test episodes; PPO rows pool {len(TRAIN_SEEDS)} training seeds x {len(TEST_SEEDS)} weeks)")
    P("| controller | "+" | ".join(METRICS)+" |\n|"+"---|"*(len(METRICS)+1))
    for c in ctr: g = raw[raw.controller == c]; P(f"| {c} | "+" | ".join(f"{g[m].mean():.3f} ± {g[m].std():.3f}" for m in METRICS)+" |")
    P("\n### Between-training-seed spread of mean cost (USD)")
    for c in ppo:
        m = raw[raw.controller == c].groupby("train_seed").cost_usd.mean(); P(f"- {c}: per-training-seed means {[round(x, 1) for x in m.values]} (std {m.std():.1f})")
    P("\n## 4. Paired comparisons (per-test-seed means; diff = first minus second; 'lower' = first has lower value; Wilcoxon p)")
    P("| comparison | metric | mean diff | first lower on | p |\n|---|---|---|---|---|")
    pairs = [(v, "rule_based_shield") for v in ppo]+[("rule_based_noshield", "rule_based_shield")]
    for a, b in pairs:
        for m in ["cost_usd", "unserved_kwh", "deferred_remaining_kwh", "peak_import_kw", "battery_degradation_usd", "violation_rate", "reward"]:
            d, w, n, p = paired(raw, a, b, m); P(f"| {a} vs {b} | {m} | {d:+.3f} | {w}/{n} | {p:.4f} |")
    P("\n## 5. Ablation (same metrics)\n| ablation | comparison | metric | mean diff | first lower on | p |\n|---|---|---|---|---|---|")
    for lab, a, b in [("forecast (no shield)", "ppo_forecast", "ppo"), ("forecast (shield)", "ppo_forecast_safe", "ppo_safe"),
                      ("shield (no forecast)", "ppo_safe", "ppo"), ("shield (forecast)", "ppo_forecast_safe", "ppo_forecast")]:
        if a in ctr and b in ctr:
            for m in ["cost_usd", "unserved_kwh", "peak_import_kw", "violation_rate", "reward"]:
                d, w, n, p = paired(raw, a, b, m); P(f"| {lab} | {a} vs {b} | {m} | {d:+.3f} | {w}/{n} | {p:.4f} |")
    P("\n## 6. Scenario robustness (mean cost USD / unserved kWh / violation rate; n=%d weeks each)" % len(SCEN_SEEDS))
    P("| scenario | "+" | ".join(ctr)+" |\n|"+"---|"*(len(ctr)+1))
    for k, g in sc.groupby("scenario"): P(f"| {k} | "+" | ".join(f"{g[g.controller==c].cost_usd.mean():.0f} / {g[g.controller==c].unserved_kwh.mean():.1f} / {g[g.controller==c].violation_rate.mean():.2f}" for c in ctr)+" |")
    P("\n## 7. Measured conclusions (generated from the numbers above)")
    ok = [c for c in ctr if raw[raw.controller == c].violation_rate.max() == 0]
    best = min(ok, key=lambda c: raw[raw.controller == c].cost_usd.mean())
    P(f"- Lowest mean cost among controllers with zero violations: **{best}** ({raw[raw.controller==best].cost_usd.mean():.1f} USD).")
    for v in ppo:
        d, w, n, p = paired(raw, v, "rule_based_shield", "cost_usd"); P(f"- {v} vs rule_based_shield, cost: {d:+.1f} USD, lower on {w}/{n} test weeks, p={p:.4f}"+(" -> measured evidence of lower cost" if d < 0 and p < 0.05 else " -> no statistically supported cost advantage"))
    P("\n## 8. Limitations\n- Synthetic data and a simplified plant; results do not transfer to real grids without validation.\n- Only 3 training seeds per variant and 20 test weeks; Wilcoxon on n=20 weeks (pooled over training seeds) is not a test across training runs.\n- Reward weights and degradation assumptions are documented but unvalidated; conclusions depend on them.\n- Persistence forecast is weak; XGBoost forecasting is not yet integrated.\n- Scenario tests use 10 weeks and fixed disturbance timing.")
    (OUT/"PHASE5_CORRECTED_RESEARCH_REPORT.md").write_text("\n".join(L), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["smoke", "train", "evaluate", "report"]); ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--device", default="cpu"); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("smoke", "train"):
        from rl.train import train
        for v in VARIANTS:
            for ts in ([TRAIN_SEEDS[0]] if a.cmd == "smoke" else TRAIN_SEEDS):
                root = ROOT/"models"/"phase5_smoke" if a.cmd == "smoke" else MODELS
                if a.cmd == "train" and (MODELS/f"{v}_ts{ts}"/"run_record.json").exists(): print("skip", v, ts); continue
                r = train(v, a.timesteps or (4096 if a.cmd == "smoke" else 200_000), ts, device=a.device, out_root=root, eval_freq=2048 if a.cmd == "smoke" else 20_000,
                          ckpt_freq=10**9); print(v, ts, "wall", r["wall_seconds"], "val", r["best_validation_reward"])
    elif a.cmd == "evaluate":
        raw, sc = evaluate_all(load_models(a.device)); raw.to_csv(OUT/"evaluation_raw.csv", index=False); sc.to_csv(OUT/"scenario_robustness.csv", index=False)
        raw.drop(columns=["seed", "train_seed"]).groupby("controller").agg(["mean", "std"]).to_csv(OUT/"evaluation_summary.csv")
        recs = [json.loads(p.read_text()) for p in sorted(MODELS.glob("*/run_record.json"))]; pd.DataFrame(recs).to_csv(OUT/"training_runs.csv", index=False); print(raw.groupby("controller").cost_usd.agg(["mean", "std", "count"]))
    else:
        write_report(pd.read_csv(OUT/"evaluation_raw.csv"), pd.read_csv(OUT/"scenario_robustness.csv"), pd.read_csv(OUT/"training_runs.csv") if (OUT/"training_runs.csv").exists() else pd.DataFrame())
        print("wrote", OUT/"PHASE5_CORRECTED_RESEARCH_REPORT.md")
if __name__ == "__main__": main()
