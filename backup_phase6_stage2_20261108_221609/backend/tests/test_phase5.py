import numpy as np, pytest, pandas as pd
from sim.config import GridConfig
from sim.battery import Battery
from rl.env import GridMindEnv
from rl.factory import SeedCycleWrapper, VAL_SEEDS, TEST_SEEDS, TRAIN_SEEDS, VARIANTS
import rl.experiment as ex

def run(env, fn, seed, scn=None): return ex.rollout(env, fn, seed, scn)
ZERO = lambda o, e: np.zeros(2); CHG = lambda o, e: np.array([1.0, 0.0])

# ---- seeds ----
def test_explicit_seed_reproducible():
    e = GridMindEnv(); e.reset(seed=7); a = e.s["demand"].copy(); e.reset(seed=8); e.reset(seed=7); assert np.allclose(a, e.s["demand"])
def test_no_seed_gives_fresh_weeks_and_reproducible_stream():
    e = GridMindEnv(seed=5); ds = []
    for _ in range(6): e.reset(); ds.append(e.s["demand"].sum())
    assert len(set(np.round(ds, 6))) == 6
    f = GridMindEnv(seed=5); ds2 = []
    for _ in range(6): f.reset(); ds2.append(f.s["demand"].sum())
    assert np.allclose(ds, ds2)                                            # same constructor seed -> same stream
    g = GridMindEnv(seed=6); g.reset(); assert abs(g.s["demand"].sum() - ds[0]) > 1e-6   # different env -> independent stream
def test_training_seed_ranges_disjoint():
    e = GridMindEnv(seed=1); e.reset(); drawn = []
    for _ in range(50): e.reset(); drawn.append(e.episode_seed)
    assert min(drawn) >= 1_000_000 and not set(drawn) & (set(VAL_SEEDS) | set(TEST_SEEDS))
    assert not set(VAL_SEEDS) & set(TEST_SEEDS) and max(TRAIN_SEEDS) + 3 + 30 < min(TEST_SEEDS)
def test_validation_wrapper_distinct_and_repeatable():
    w = SeedCycleWrapper(GridMindEnv(), VAL_SEEDS); sums = []
    for _ in range(len(VAL_SEEDS)): w.reset(); sums.append(round(w.env.s["demand"].sum(), 4))
    assert len(set(sums)) == len(VAL_SEEDS)
    w.reset(); assert round(w.env.s["demand"].sum(), 4) == sums[0]         # cycles back
def test_vec_env_streams_independent():
    pytest.importorskip("stable_baselines3")
    from rl.factory import make_train_env
    v = make_train_env("ppo", 11, 4); v.seed(11); v.reset(); sums = [e.unwrapped.s["demand"].sum() for e in v.envs]
    assert len(set(np.round(sums, 4))) == 4

# ---- mandatory protection ----
def test_hard_protection_always_on_even_without_shield():
    e = GridMindEnv(use_safety=False); e.reset(seed=1)
    for _ in range(100): e.step(np.array([1.0, 0]))
    assert e.battery.soc <= e.cfg.soc_hard_max + 1e-9
    for _ in range(60): e.step(np.array([-1.0, 0]))
    assert e.battery.soc >= e.cfg.soc_hard_min - 1e-9
def test_thermal_trip():
    b = Battery(GridConfig()); b.temp = 56; assert b.step(100, 20) == 0
def test_shield_keeps_soft_window_and_zero_violations():
    e = GridMindEnv(use_safety=True); r = run(e, CHG, 3); assert r["violation_rate"] == 0 and r["soc_max"] <= 0.9 + 1e-9
    r2 = run(GridMindEnv(use_safety=False), CHG, 3); assert r2["violation_rate"] > 0 and r2["soc_max"] <= 0.95 + 1e-9

# ---- accounting ----
@pytest.mark.parametrize("fn", [ZERO, CHG, lambda o, e: np.array([-1.0, -1.0])])
def test_renewable_identity_and_cost_decomposition(fn):
    for sd in (100, 101):
        e = GridMindEnv(use_safety=False); r = run(e, fn, sd)
        assert r["self_consumption_kwh"] + r["renewable_export_kwh"] + r["renewable_curtailed_kwh"] == pytest.approx(r["renewable_gen_kwh"], rel=1e-9)
        assert r["cost_usd"] == pytest.approx(r["import_cost_usd"] - r["export_revenue_usd"] + r["battery_degradation_usd"] + r["terminal_soc_adj_usd"])
        assert r["renewable_export_kwh"] >= -1e-9 and 0 <= r["renewable_utilization"] <= 1
def test_exports_not_counted_as_unused():
    r = run(GridMindEnv(), ZERO, 100); assert r["renewable_export_kwh"] > 0 and r["renewable_utilization"] >= 1 - r["renewable_curtailed_kwh"]/r["renewable_gen_kwh"] - 1e-12
def test_curtailment_breakdown_sums_to_total_bound():
    c = GridConfig(solar_peak_kw=1500, wind_rated_kw=1000); e = GridMindEnv(cfg=c); r = run(e, ZERO, 100)
    assert r["curtailed_kwh"] > 0
    parts = r["curtail_avoidable_kwh"] + r["curtail_structural_soc_full_kwh"] + r["curtail_structural_power_limited_kwh"]
    assert parts == pytest.approx(r["curtailed_kwh"], rel=1e-9)
def test_terminal_soc_valuation_sign_and_value():
    e = GridMindEnv(use_safety=True); r = run(e, lambda o, x: np.array([-1.0, 0]), 100)       # ends with lower SOC than start
    assert r["terminal_soc"] < 0.5 and r["terminal_soc_adj_usd"] > 0
    assert r["terminal_soc_adj_usd"] == pytest.approx((0.5 - r["terminal_soc"])*500*e.mean_price*0.95)
    r2 = run(GridMindEnv(), lambda o, x: np.array([1.0, 0]), 100); assert r2["terminal_soc_adj_usd"] < 0
def test_deferred_load_penalised_separately_from_unserved():
    e = GridMindEnv(); e.reset(seed=100); last = None; rew = 0
    for _ in range(e.cfg.steps): _, r, _, tr, info = e.step(np.array([0, -1.0])); rew += r; last = info
    s = e.summary(); assert s["deferred_remaining_kwh"] > 0 and s["unserved_kwh"] == 0
    assert last["telemetry"]["reward_terms"]["terminal_backlog"] == pytest.approx(s["deferred_remaining_kwh"]*e.cfg.w_terminal_backlog)
def test_reward_equals_negative_scaled_terms():
    e = GridMindEnv(); e.reset(seed=1)
    for _ in range(e.cfg.steps):
        _, r, _, tr, info = e.step(e.action_space.sample()); assert r == pytest.approx(-sum(info["telemetry"]["reward_terms"].values())/e.cfg.reward_scale)
def test_unserved_not_also_charged_as_grid_cost():
    e = GridMindEnv(); e.reset(seed=0); e.apply_scenario("grid_outage", 3); _, _, _, _, info = e.step(np.zeros(2)); t = info["telemetry"]["reward_terms"]
    assert t["grid"] == pytest.approx(-0.0) or t["grid"] <= 0; assert t["unserved"] > 0
def test_degradation_calibration_documented():
    c = GridConfig(); assert c.deg_cost_per_kwh == pytest.approx(250/(2*4000*0.8))
def test_equivalent_full_cycles():
    e = GridMindEnv(); r = run(e, CHG, 100); assert r["equivalent_full_cycles"] == pytest.approx(r["throughput_kwh"]/1000)
def test_capacity_reduction_scenario():
    e = GridMindEnv(); e.reset(seed=1); e.apply_scenario("battery_capacity_reduction", 5); e.step(np.zeros(2)); assert e.battery.capacity == 250

# ---- evaluation logic ----
def test_evaluate_all_pipeline_with_stub_policy(tmp_path, monkeypatch):
    fake = lambda o: np.array([0.0, 0.0], dtype=np.float32)
    raw, sc = ex.evaluate_all([("ppo", 11, fake), ("ppo_forecast_safe", 11, fake)], seeds=[100, 101, 102], scen_seeds=[100, 101])
    assert set(raw.controller) == {"rule_based_shield", "rule_based_noshield", "ppo", "ppo_forecast_safe"} and len(raw) == 12
    assert set(sc.scenario) == set(ex.SCENARIOS) and len(sc) == 4*2*len(ex.SCENARIOS)
    # paired comparison uses identical seeds
    d, w, n, p = ex.paired(raw, "ppo", "ppo", "cost_usd"); assert d == 0 and n == 3
    # deterministic
    raw2, _ = ex.evaluate_all([("ppo", 11, fake), ("ppo_forecast_safe", 11, fake)], seeds=[100, 101, 102], scen_seeds=[100]); assert np.allclose(raw.cost_usd, raw2.cost_usd)
    monkeypatch.setattr(ex, "OUT", tmp_path); ex.write_report(raw, sc, pd.DataFrame()); t = (tmp_path/"PHASE5_CORRECTED_RESEARCH_REPORT.md").read_text()
    assert "Scenario robustness" in t and "Limitations" in t
def test_scenario_solar_disruption_zero_solar_in_window():
    e = GridMindEnv(); e.reset(seed=100); e.t = 72; e.apply_scenario("solar_failure", 48); assert e._cur()[0] == 0

def test_ppo_train_save_load_smoke(tmp_path):
    pytest.importorskip("stable_baselines3")
    from rl.train import train
    from stable_baselines3 import PPO
    rec = train("ppo_forecast_safe", timesteps=1024, n_envs=2, n_steps=128, batch_size=64, eval_freq=512, ckpt_freq=10**9, device="cpu", out_root=tmp_path)
    m = PPO.load(str(tmp_path/rec["run_id"]/"final_model")); env = GridMindEnv(); o, _ = env.reset(seed=0)
    a1, _ = m.predict(o, deterministic=True); a2, _ = m.predict(o, deterministic=True)
    assert np.allclose(a1, a2) and env.action_space.contains(a1) and (tmp_path/rec["run_id"]/"evaluations.npz").exists()
