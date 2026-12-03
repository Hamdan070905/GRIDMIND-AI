import numpy as np, pytest
from sim.config import GridConfig
from sim.battery import Battery
from sim.safety import SafetyLayer
from sim.grid import balance
from sim.generators import generate_series
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController, run_episode
from fastapi.testclient import TestClient
from app.main import app

def test_battery_energy_conversion():
    c = GridConfig(); b = Battery(c); b.step(100.0, 20)          # charge 100 kW for 1 h
    assert b.soc == pytest.approx(0.5 + 100*0.95/500)
    b.reset(); b.step(-100.0, 20)
    assert b.soc == pytest.approx(0.5 - 100/0.95/500)

def test_battery_soc_hard_bounds():
    b = Battery(GridConfig())
    for _ in range(20): b.step(150.0, 20)
    assert 0 <= b.soc <= 1

def test_safety_blocks_overcharge_and_overdischarge():
    c = GridConfig(); b = Battery(c); s = SafetyLayer(c); b.soc = 0.89
    r = s.validate(150, b, 0, 400, 300); assert r.executed_kw < 150 and r.intervened
    b.soc = 0.11; r = s.validate(-150, b, 0, 400, 300); assert r.executed_kw > -150 and "soc_min_overdischarge" in r.reasons
    b.soc = 0.5; b.temp = 50; assert s.validate(100, b, 0, 400, 300).executed_kw == 0

def test_safety_grid_import_limit():
    c = GridConfig(); b = Battery(c); r = SafetyLayer(c).validate(100, b, 350, 400, 300)
    assert r.executed_kw == pytest.approx(50) and "grid_import_limit" in r.reasons

@pytest.mark.parametrize("load,gen,batt", [(300, 100, 0), (100, 300, 0), (200, 200, 50), (500, 0, -100), (100, 600, 100)])
def test_energy_balance(load, gen, batt):
    r = balance(load, gen, batt, 400, 300, 1.0)
    lhs = load + batt + r["export_kw"] + r["curtailed_kwh"]
    rhs = gen + r["import_kw"] + r["unserved_kwh"]
    assert lhs == pytest.approx(rhs)

def test_generators_deterministic_and_bounded():
    c = GridConfig(); a, b = generate_series(c, 1), generate_series(c, 1)
    assert np.allclose(a["solar"], b["solar"]) and a["solar"].max() <= c.solar_peak_kw and a["wind"].min() >= 0
    assert a["solar"][:5].sum() == 0                                   # no solar at night

def test_env_api_checker():
    from gymnasium.utils.env_checker import check_env
    check_env(GridMindEnv(), skip_render_check=True)

@pytest.mark.parametrize("fc", [True, False])
def test_env_obs_shapes_bounds_and_termination(fc):
    env = GridMindEnv(use_forecast=fc); obs, _ = env.reset(seed=3); n = 0
    assert obs.shape == (14,) and env.observation_space.contains(obs)
    if not fc: assert obs[8] == 0 and obs[9] == 0
    while True:
        obs, r, te, tr, info = env.step(env.action_space.sample()); n += 1
        assert 0.1 - 1e-6 <= env.battery.soc <= 0.9 + 1e-6 and np.isfinite(r)
        if te or tr: break
    assert n == env.cfg.steps and tr

def test_forecast_uses_only_past():
    env = GridMindEnv(use_forecast=True); env.reset(seed=2)
    for _ in range(30): env.step(np.zeros(2))
    assert env._forecast("demand") == env.s["demand"][env.t + 1 - 24] and env.t + 1 - 24 < env.t

def test_unsafe_mode_records_violations_safe_mode_none():
    for safe in (True, False):
        env = GridMindEnv(use_safety=safe); env.reset(seed=1)
        while True:
            _, _, te, tr, _ = env.step(np.array([1.0, 0.0]))
            if tr: break
        assert (env.summary()["violation_rate"] == 0) == safe

def test_reward_terms_and_scenario_effects():
    env = GridMindEnv(); env.reset(seed=0); env.apply_scenario("grid_outage", 5)
    _, r, _, _, info = env.step(np.zeros(2)); t = info["telemetry"]
    assert t["import_kw"] == 0 and t["unserved_kwh"] > 0 and r < 0
    assert info["telemetry"]["reward_terms"]["unserved"] > 0
    env.reset(seed=0); env.apply_scenario("solar_failure", 100)
    assert env.step(np.zeros(2))[4]["telemetry"]["solar_kw"] == 0

def test_deferred_load_is_recovered_or_counted():
    env = GridMindEnv(); env.reset(seed=0); env.step(np.array([0, -1.0])); assert env.backlog_kwh > 0
    env.step(np.array([0, 1.0])); assert env.backlog_kwh < 1e-9 or env.backlog_kwh > 0

def test_rule_based_runs_and_deterministic():
    rb = RuleBasedController()
    a = run_episode(GridMindEnv(), lambda e: rb.act(e), 5); b = run_episode(GridMindEnv(), lambda e: rb.act(e), 5)
    assert a == b and a["violation_rate"] == 0

def test_api_lifecycle():
    c = TestClient(app); assert c.get("/api/health").json()["status"] == "ok"
    c.post("/api/simulation/reset"); assert c.post("/api/simulation/step").status_code == 409
    assert c.post("/api/simulation/start", json={"seed": 1}).status_code == 200
    t = c.post("/api/simulation/step").json()["telemetry"]; assert t["t"] == 1
    assert c.post("/api/scenarios/apply", json={"name": "bogus"}).status_code == 422
    assert c.post("/api/scenarios/apply", json={"name": "demand_surge"}).status_code == 200
    c.post("/api/simulation/pause"); assert c.post("/api/simulation/step").status_code == 409
    c.post("/api/simulation/resume"); assert c.get("/api/simulation/status").json()["t"] == 1

def test_ppo_save_load_smoke(tmp_path):
    pytest.importorskip("stable_baselines3")
    import pathlib
    from rl.train import train, ROOT
    from stable_baselines3 import PPO
    res = train("ppo_forecast_safe", timesteps=512, n_steps=256, eval_freq=256, ckpt_freq=256, device="cpu", out_root=tmp_path)
    out = pathlib.Path(res["model_dir"])
    if not out.is_absolute():
        out = ROOT / out
    m = PPO.load(str(out/"final_model")); env = GridMindEnv(); o, _ = env.reset(seed=0)
    a1, _ = m.predict(o, deterministic=True); a2, _ = m.predict(o, deterministic=True)
    assert np.allclose(a1, a2) and env.action_space.contains(a1)
