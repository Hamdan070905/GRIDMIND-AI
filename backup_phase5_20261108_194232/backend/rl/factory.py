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
    """reset() with no seed cycles through a fixed list of seeds -> N distinct, repeatable validation weeks."""
    def __init__(self, env, seeds): super().__init__(env); self.seeds = list(seeds); self.i = 0
    def reset(self, *, seed=None, options=None):
        if seed is None: seed = self.seeds[self.i % len(self.seeds)]; self.i += 1
        return self.env.reset(seed=seed, options=options)

def make_train_env(variant, train_seed, n_envs=4):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
    f, s = VARIANTS[variant]
    return DummyVecEnv([(lambda i=i: Monitor(GridMindEnv(use_forecast=f, use_safety=s, seed=train_seed * 100_003 + i))) for i in range(n_envs)])

def make_val_env(variant):
    from stable_baselines3.common.monitor import Monitor
    f, s = VARIANTS[variant]
    return Monitor(SeedCycleWrapper(GridMindEnv(use_forecast=f, use_safety=s), VAL_SEEDS))
