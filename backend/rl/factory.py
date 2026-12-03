"""Torch-free helpers: variants, seed ranges, env factories. Seed policy (disjoint ranges):
 training episodes: explicit first seeds 11..36 then draws from [1_000_000, 2^31) ; validation: 5000-5004 ; test: 100-119."""
import gymnasium as gym
from rl.env import GridMindEnv

VARIANTS = {"ppo": (False, False), "ppo_forecast": (True, False), "ppo_safe": (False, True), "ppo_forecast_safe": (True, True)}
TRAIN_SEEDS = [11, 22, 33]
VAL_SEEDS = [5000 + i for i in range(5)]
TEST_SEEDS = list(range(100, 120))
SCEN_SEEDS = list(range(100, 110))

class SeedCycleWrapper(gym.Wrapper):
    """reset() with no seed cycles through a fixed list of seeds -> N distinct, repeatable validation weeks.
    Supports set_next_seed() to force the next reset to use an explicit evaluation seed without being
    desynchronized by DummyVecEnv automatic post-termination resets.
    """
    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds = list(seeds)
        self.i = 0
        self.explicit_seed = None

    def set_next_seed(self, seed: int):
        self.explicit_seed = seed

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.explicit_seed = None
            return self.env.reset(seed=seed, options=options)
        if self.explicit_seed is not None:
            s = self.explicit_seed
            self.explicit_seed = None
            return self.env.reset(seed=s, options=options)
        seed = self.seeds[self.i % len(self.seeds)]
        self.i += 1
        return self.env.reset(seed=seed, options=options)


class EpisodeSummaryCaptureWrapper(gym.Wrapper):
    """Captures the environment's final summary upon termination/truncation
    and attaches it to the info dict under 'episode_summary' BEFORE DummyVecEnv
    automatically calls reset().
    """
    def __init__(self, env):
        super().__init__(env)
        self.last_summary = None

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            raw = self.env.unwrapped
            self.last_summary = raw.summary()
            info["episode_summary"] = dict(self.last_summary)
        return obs, reward, terminated, truncated, info


def make_train_env(variant, train_seed, n_envs=4, norm_obs=True, norm_reward=False, clip_obs=10.0):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    f, s = VARIANTS[variant]
    venv = DummyVecEnv([(lambda i=i: Monitor(GridMindEnv(use_forecast=f, use_safety=s, seed=train_seed * 100_003 + i))) for i in range(n_envs)])
    if norm_obs or norm_reward:
        venv = VecNormalize(venv, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=clip_obs)
    return venv

def make_val_env(variant, norm_obs=True, norm_reward=False, clip_obs=10.0):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    f, s = VARIANTS[variant]
    venv = DummyVecEnv([lambda: Monitor(SeedCycleWrapper(GridMindEnv(use_forecast=f, use_safety=s), VAL_SEEDS))])
    if norm_obs or norm_reward:
        venv = VecNormalize(venv, norm_obs=norm_obs, norm_reward=norm_reward, clip_obs=clip_obs)
        venv.training = False
    return venv

def make_eval_env_from_norm(variant, norm_path=None, seeds=None):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import pathlib
    f, s = VARIANTS[variant]
    target_seeds = seeds if seeds is not None else VAL_SEEDS
    venv = DummyVecEnv([lambda: Monitor(EpisodeSummaryCaptureWrapper(SeedCycleWrapper(GridMindEnv(use_forecast=f, use_safety=s), target_seeds)))])
    if norm_path and pathlib.Path(norm_path).exists():
        venv = VecNormalize.load(str(norm_path), venv)
        venv.training = False
        venv.norm_reward = False
    return venv
