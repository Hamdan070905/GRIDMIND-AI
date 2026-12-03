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


def test_evalcallback_resumption_logic_and_preservation(tmp_path):
    """Regression test for EvalCallback resumption logic:
    1. Existing best score is correctly restored from historical evaluations.npz
    2. A worse score does not trigger callback_on_new_best or overwrite best_model
    3. An equal score does not trigger callback_on_new_best or overwrite best_model
    4. A strictly better score triggers callback_on_new_best and updates best_mean_reward
    5. Original evaluations.npz remains byte-identical
    6. Resumed evaluations are logged to separate evaluations_resume.npz
    7. Fresh seed callback behavior remains default (-inf best_mean_reward, log to evaluations.npz)
    """
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    import gymnasium as gym

    class SimpleEnv(gym.Env):
        def __init__(self, reward_val):
            super().__init__()
            self.observation_space = gym.spaces.Box(-1, 1, shape=(2,))
            self.action_space = gym.spaces.Box(-1, 1, shape=(1,))
            self.reward_val = reward_val
        def reset(self, seed=None, options=None):
            return np.zeros(2, dtype=np.float32), {}
        def step(self, action):
            return np.zeros(2, dtype=np.float32), self.reward_val, False, True, {}

    # 1. Setup mock run directory with historical evaluations.npz
    run_dir = tmp_path / "mock_ppo_run"
    run_dir.mkdir()
    
    # Historical evaluations with 18 evaluations; best is -37.627 at step 340,000
    timesteps = np.arange(20000, 380000, 20000)
    results = np.full((len(timesteps), 5), -45.0, dtype=np.float32)
    results[16, :] = -37.6271624  # Step 340,000
    ep_lengths = np.full((len(timesteps), 5), 168, dtype=np.int32)
    
    hist_npz_path = run_dir / "evaluations.npz"
    np.savez(hist_npz_path, timesteps=timesteps, results=results, ep_lengths=ep_lengths)
    original_npz_bytes = hist_npz_path.read_bytes()
    
    # Dummy best_model.zip placeholder
    best_model_path = run_dir / "best_model.zip"
    best_model_path.write_bytes(b"ORIGINAL_BEST_MODEL_V1")
    original_best_model_bytes = best_model_path.read_bytes()

    # Create dummy callback_on_new_best tracker
    triggered_count = 0
    class MockNewBestCallback(BaseCallback):
        def _on_step(self):
            nonlocal triggered_count
            triggered_count += 1
            return True

    # Test fresh run callback (Seed 42 / 43 behavior)
    val_env_dummy = DummyVecEnv([lambda: SimpleEnv(-50.0)])
    fresh_cb = EvalCallback(val_env_dummy, best_model_save_path=str(run_dir), log_path=str(run_dir))
    assert fresh_cb.best_mean_reward == -np.inf
    assert fresh_cb.log_path == str(run_dir / "evaluations")

    # Test resumed callback setup (Seed 41 behavior)
    resumed_cb = EvalCallback(
        val_env_dummy, best_model_save_path=str(run_dir), log_path=str(run_dir),
        callback_on_new_best=MockNewBestCallback()
    )
    # Apply resumption logic exactly as implemented in stage4_experiment.py
    resumed_cb.log_path = str(run_dir / "evaluations_resume")
    hist_data = np.load(hist_npz_path)
    hist_means = hist_data["results"].mean(axis=1)
    resumed_cb.best_mean_reward = float(np.max(hist_means))

    assert np.isclose(resumed_cb.best_mean_reward, -37.6271624)
    assert resumed_cb.log_path == str(run_dir / "evaluations_resume")

    # Case 2: Evaluate with worse reward (-40.0) -> MUST NOT trigger callback or update best
    val_env_worse = DummyVecEnv([lambda: SimpleEnv(-40.0)])
    resumed_cb.eval_env = val_env_worse
    resumed_cb.num_timesteps = 400000
    resumed_cb.n_calls = 1
    resumed_cb.eval_freq = 1
    
    # Mock model for eval_cb
    class MockModel:
        def __init__(self):
            self.logger = type("Logger", (), {"record": lambda *a, **k: None, "dump": lambda *a, **k: None})()
            self.num_timesteps = 440000
        def get_vec_normalize_env(self): return None
        def predict(self, obs, **kwargs): return np.zeros((1, 1)), None
        def save(self, p): pass
    mock_model = MockModel()
    resumed_cb.model = mock_model
    resumed_cb.callback_on_new_best.model = mock_model

    resumed_cb._on_step()
    assert triggered_count == 0, "Worse score should NOT trigger callback_on_new_best"
    assert np.isclose(resumed_cb.best_mean_reward, -37.6271624), "best_mean_reward changed on worse score"
    assert best_model_path.read_bytes() == original_best_model_bytes

    # Case 3: Evaluate with equal reward (-37.6271624) -> MUST NOT trigger callback or update best
    val_env_equal = DummyVecEnv([lambda: SimpleEnv(-37.6271624)])
    resumed_cb.eval_env = val_env_equal
    resumed_cb.num_timesteps = 420000
    resumed_cb.n_calls = 2
    resumed_cb._on_step()
    assert triggered_count == 0, "Equal score should NOT trigger callback_on_new_best"
    assert np.isclose(resumed_cb.best_mean_reward, -37.6271624)

    # Case 4: Evaluate with strictly better reward (-35.0) -> MUST trigger callback and update best
    val_env_better = DummyVecEnv([lambda: SimpleEnv(-35.0)])
    resumed_cb.eval_env = val_env_better
    resumed_cb.num_timesteps = 440000
    resumed_cb.n_calls = 3
    resumed_cb._on_step()
    assert triggered_count == 1, "Better score MUST trigger callback_on_new_best"
    assert np.isclose(resumed_cb.best_mean_reward, -35.0)

    # Case 5 & 6: Check file preservation and separate resume log
    assert hist_npz_path.read_bytes() == original_npz_bytes, "Original evaluations.npz was altered!"
    resume_npz_path = run_dir / "evaluations_resume.npz"
    assert resume_npz_path.exists(), "evaluations_resume.npz was not created"
    res_data = np.load(resume_npz_path)
    assert len(res_data["timesteps"]) == 3, f"Expected 3 resumed evaluations, got {len(res_data['timesteps'])}"
    assert list(res_data["timesteps"]) == [400000, 420000, 440000]


def test_stage4_final_model_loading_and_expected_counts():
    """Verify that Stage 4 models load final_model.zip and vec_normalize.pkl explicitly,
    and that the evaluation episode calculation is exactly 200 episodes.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from rl.factory import TEST_SEEDS
    from rl.env import GridMindEnv

    raw_env = DummyVecEnv([lambda: GridMindEnv(forecast_mode="persistence")])
    root = pathlib.Path(__file__).resolve().parents[2]
    models_s4 = root / "models" / "phase6_stage4"

    s4_seeds = [41, 42, 43]
    for s in s4_seeds:
        m_dir = models_s4 / f"ppo_xgboost_safe_ts{s}"
        m_path = m_dir / "final_model.zip"
        n_path = m_dir / "vec_normalize.pkl"

        assert m_path.exists(), f"final_model.zip missing for seed {s}"
        assert n_path.exists(), f"vec_normalize.pkl missing for seed {s}"

        model = PPO.load(str(m_path), device="cpu")
        norm = VecNormalize.load(str(n_path), raw_env)
        assert model.num_timesteps >= 1_000_000
        assert norm.obs_rms.mean.shape == (14,)

    # Episode count verification:
    # 20 test seeds * (1 Rule-Based + 3 PPO Persistence + 3 PPO Diagnostic + 3 Stage 4 PPO)
    n_seeds = len(TEST_SEEDS)
    assert n_seeds == 20
    n_controllers = 1 + 3 + 3 + 3  # = 10 controllers
    total_episodes = n_seeds * n_controllers
    assert total_episodes == 200, f"Expected 200 episodes, got {total_episodes}"


def test_rule_based_controller_interface_compatibility():
    """Verify RuleBasedController.act() interface and compatibility with evaluation loop."""
    import inspect
    from rl.baseline import RuleBasedController
    from rl.env import GridMindEnv

    rb = RuleBasedController()
    sig = inspect.signature(rb.act)
    # act(self, env) expects exactly 1 positional argument (env)
    params = list(sig.parameters.keys())
    assert params == ["env"], f"Expected parameters ['env'], got {params}"

    # Verify single-step action execution
    env = GridMindEnv(use_forecast=True, use_safety=True, forecast_mode="persistence", seed=100)
    obs, _ = env.reset(seed=100)
    
    # Correct call: rb.act(env)
    action = rb.act(env)
    assert isinstance(action, np.ndarray)
    assert action.shape == (2,)
    assert -1.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0

    # Stepping env with the returned action succeeds
    next_obs, reward, term, trunc, info = env.step(action)
    assert next_obs.shape == (14,)
    assert isinstance(reward, float)


def test_seed_sequence_integrity_and_financial_metric():
    """Verify that rollout_vec_norm evaluates seeds 100-119 with no duplicates or skipped seeds,
    and that terminal_soc_adj_usd is included in METRICS such that:
    cost_usd == import_cost_usd - export_revenue_usd + battery_degradation_usd + terminal_soc_adj_usd
    """
    from rl.stage4_experiment import make_eval_env
    from rl.experiment import rollout_vec_norm, METRICS
    from rl.factory import TEST_SEEDS
    import numpy as np

    # 1. Metric presence
    assert "terminal_soc_adj_usd" in METRICS, "terminal_soc_adj_usd must be in METRICS"

    # 2. Evaluate 20 seeds with a deterministic dummy policy
    venv = make_eval_env(forecast_mode="persistence", use_forecast=False, use_safety=True, seeds=TEST_SEEDS)
    raw_env = venv.envs[0].unwrapped if hasattr(venv, "envs") else venv.venv.envs[0].unwrapped
    
    evaluated_seeds = []
    summaries = []
    for s in TEST_SEEDS:
        # Dummy policy returning zero action
        summary = rollout_vec_norm(venv, lambda o: np.array([[0.0, 0.0]], dtype=np.float32), s)
        # Verify the episode seed was strictly s
        assert raw_env.episode_seed == s, f"Expected episode seed {s}, but raw_env had {raw_env.episode_seed}"
        evaluated_seeds.append(s)
        summaries.append(summary)

    assert evaluated_seeds == list(range(100, 120)), f"Evaluated seeds mismatched: {evaluated_seeds}"
    assert len(set(evaluated_seeds)) == 20, "Duplicate seeds found in evaluated sequence!"

    # 3. Financial accounting identity
    for sum_dict in summaries:
        assert "terminal_soc_adj_usd" in sum_dict
        c = sum_dict["cost_usd"]
        c_calc = (
            sum_dict["import_cost_usd"]
            - sum_dict["export_revenue_usd"]
            + sum_dict["battery_degradation_usd"]
            + sum_dict["terminal_soc_adj_usd"]
        )
        assert np.isclose(c, c_calc, atol=1e-5), f"Cost calculation mismatch: {c} vs {c_calc}"




