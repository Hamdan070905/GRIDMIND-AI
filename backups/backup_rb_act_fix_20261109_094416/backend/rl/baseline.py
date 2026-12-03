"""Rule-based controller (E1). No learning."""
import numpy as np
class RuleBasedController:
    def act(self, env):
        sol, wnd, dem, price = env._cur(); hod = env.s["hod"][env.t]; surplus = sol + wnd - dem
        if surplus > 0: b = min(surplus/env.cfg.batt_pmax_kw, 1.0)
        elif 17 <= hod < 21: b = -1.0
        elif price < 0.10 and env.battery.soc < 0.6: b = 0.5
        else: b = 0.0
        return np.array([b, 0.0], dtype=np.float32)

def run_episode(env, policy_fn, seed):
    env.reset(seed=seed); done = False
    while not done:
        _, _, term, trunc, _ = env.step(policy_fn(env)); done = term or trunc
    return env.summary()
