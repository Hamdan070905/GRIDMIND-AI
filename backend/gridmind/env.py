"""GridMindEnv: microgrid Gymnasium environment.
Sign convention: battery action a_b in [-1,1]; +1 = CHARGE at max power, -1 = DISCHARGE.
Flex action a_f in [-1,1]: a_f>0 defers up to FLEX_FRAC of flexible load (deferred energy returns next step), a_f<0 releases backlog.
Obs (12): soc, temp, demand, solar, wind, price, sin(h), cos(h), fc_demand, fc_ren, prev_batt_action, backlog (all ~[0,1]).
Forecasts use ONLY past data: value from same hour 24h earlier (seasonal-naive), zero-filled on day 1; zeros if use_forecast=False.
Reward: R=-(w_g*C_grid + w_b*C_batt + w_u*C_unserved + w_w*C_waste + w_p*C_peak + w_f*C_flex), each term normalised by a scale."""
import numpy as np, gymnasium as gym
from gymnasium import spaces

CFG = dict(cap=500.0, pmax=100.0, eta_c=0.95, eta_d=0.95, soc_min=0.1, soc_max=0.9, t_max=45.0,
           imp_max=400.0, exp_max=200.0, dt=1.0, flex_frac=0.2, steps=168,
           w=dict(grid=1.0, batt=0.5, unserved=5.0, waste=0.2, peak=0.3, flex=0.2))

def make_profiles(seed, steps, scn=None):
    r = np.random.default_rng(seed); n = steps + 24; h = np.arange(n) % 24
    cloud = np.clip(1 - 0.5 * np.abs(np.convolve(r.normal(size=n), np.ones(12) / 12, "same")) * 4, 0.3, 1)
    solar = 250 * np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) * cloud
    w = np.zeros(n); w[0] = 0.5
    for i in range(1, n): w[i] = np.clip(0.9 * w[i-1] + 0.1 * 0.45 + 0.12 * r.normal(), 0, 1)
    wind = 150 * w
    demand = (200 + 60 * np.exp(-0.5 * ((h - 19) / 2.5) ** 2) + 30 * np.exp(-0.5 * ((h - 8) / 2) ** 2)) * (1 + 0.06 * r.normal(size=n))
    price = np.where((h >= 17) & (h < 21), 0.30, np.where((h >= 7) & (h < 17), 0.15, 0.08)) * (1 + 0.1 * r.normal(size=n))
    if scn == "solar_failure": solar = solar * 0.1
    if scn == "demand_surge": demand = demand * 1.3
    if scn == "price_spike": price = price * 2.5
    if scn == "wind_drop": wind = wind * 0.2
    return dict(solar=solar, wind=wind, demand=np.maximum(demand, 50), price=np.maximum(price, 0.02))

class GridMindEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, use_forecast=True, safety=True, seed=0, cfg=None, scenario=None, fixed_seed=None):
        self.c = {**CFG, **(cfg or {})}; self.uf, self.safety, self.scn = use_forecast, safety, scenario
        self.base_seed, self.fixed_seed = seed, fixed_seed
        self.observation_space = spaces.Box(-2, 3, (12,), np.float32)
        self.action_space = spaces.Box(-1, 1, (2,), np.float32)
        self._ep = 0
    def _obs(self):
        t, c, p = self.t, self.c, self.p; h = t % 24; k = t + 24
        fd = p["demand"][k - 24] / 300 if (self.uf and t >= 0 and k - 24 >= 0 and t >= 24) else 0.0
        fr = (p["solar"][k - 24] + p["wind"][k - 24]) / 400 if (self.uf and t >= 24) else 0.0
        return np.array([self.soc, self.temp / c["t_max"], p["demand"][k] / 300, p["solar"][k] / 250, p["wind"][k] / 150,
                         p["price"][k] / 0.3, np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24), fd, fr, self.prev, self.backlog / 100], np.float32)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = self.fixed_seed if self.fixed_seed is not None else (seed if seed is not None else self.base_seed * 100003 + self._ep)
        self._ep += 1; self.p = make_profiles(s, self.c["steps"], self.scn)
        self.t = 0; self.soc = 0.5; self.temp = 25.0; self.prev = 0.0; self.backlog = 0.0; self.peak = 0.0
        self.m = dict(cost=0, ren_used=0, ren_total=0, unserved=0, peak=0, degr=0, viol=0, interv=0, reward=0, steps=0)
        return self._obs(), {}
    def step(self, action):
        c, p, k = self.c, self.p, self.t + 24
        ab, af = float(np.clip(action[0], -1, 1)), float(np.clip(action[1], -1, 1))
        prop = ab; reasons = []
        P = ab * c["pmax"]  # +charge kW (grid side)
        if self.safety:
            if P > 0:
                room = (c["soc_max"] - self.soc) * c["cap"] / (c["eta_c"] * c["dt"]); 
                if P > room: P = max(room, 0); reasons.append("soc_max")
                if self.temp >= c["t_max"] - 2 and P != 0: P = 0; reasons.append("temp")
            else:
                avail = (self.soc - c["soc_min"]) * c["cap"] * c["eta_d"] / c["dt"]
                if -P > avail: P = -max(avail, 0); reasons.append("soc_min")
                if self.temp >= c["t_max"] - 2 and P != 0: P = 0; reasons.append("temp")
        # physical update (hard bounds 0..1 even without safety layer)
        e = P * c["eta_c"] * c["dt"] if P > 0 else P / c["eta_d"] * c["dt"]
        new = np.clip(self.soc + e / c["cap"], 0.0, 1.0)
        real_P = ((new - self.soc) * c["cap"] / (c["eta_c"] if P > 0 else 1 / c["eta_d"])) / c["dt"] if P != 0 else 0.0
        viol = int(new < c["soc_min"] - 1e-6 or new > c["soc_max"] + 1e-6 or self.temp > c["t_max"])
        degr = abs(new - self.soc) * c["cap"] * 0.05  # 0.05 currency-units per kWh throughput (estimate)
        self.soc = float(new); P = real_P
        self.temp = float(np.clip(self.temp + 8 * abs(P) / c["pmax"] - 0.15 * (self.temp - 25), 15, 80))
        # flexible load
        flex_dem = c["flex_frac"] * p["demand"][k]
        if af > 0: d = min(af * flex_dem, flex_dem); self.backlog += d
        else: d = -min(-af * self.backlog, self.backlog); self.backlog += d
        if self.backlog > 100: self.backlog -= (self.backlog - 100); d = d  # cap
        demand = p["demand"][k] - d
        ren = p["solar"][k] + p["wind"][k]
        net = demand + P - ren  # >0 import
        unserved = max(0.0, net - c["imp_max"]); grid = min(max(net, 0), c["imp_max"])
        exp = min(max(-net, 0), c["exp_max"]); waste = max(0.0, -net - c["exp_max"])
        ren_used = ren - waste
        cost = (grid * p["price"][k] - exp * p["price"][k] * 0.5) * c["dt"]
        self.peak = max(self.peak, grid); w = c["w"]
        r = -(w["grid"] * cost / 40 + w["batt"] * degr / 5 + w["unserved"] * unserved / 50 + w["waste"] * waste / 50
              + w["peak"] * grid / 400 + w["flex"] * abs(d) / 40) - 2.0 * viol
        m = self.m; m["cost"] += cost; m["ren_used"] += ren_used; m["ren_total"] += ren; m["unserved"] += unserved
        m["degr"] += degr; m["viol"] += viol; m["interv"] += int(bool(reasons)); m["reward"] += r; m["steps"] += 1; m["peak"] = self.peak
        self.prev = P / c["pmax"]; self.t += 1
        trunc = self.t >= c["steps"]
        info = dict(proposed=prop, executed=P / c["pmax"], reasons=reasons, grid_import=grid, grid_export=exp, solar=p["solar"][k],
                    wind=p["wind"][k], demand=demand, soc=self.soc, temp=self.temp, cost=cost, unserved=unserved, waste=waste, violation=viol)
        return self._obs() if not trunc else self._obs_end(), float(r), False, trunc, info
    def _obs_end(self):
        self.t -= 1; o = self._obs(); self.t += 1; return o
    def summary(self):
        m = self.m
        return dict(cost=m["cost"], renewable_util=m["ren_used"] / max(m["ren_total"], 1e-9), unserved_kwh=m["unserved"], peak_kw=m["peak"],
                    degradation=m["degr"], reward=m["reward"], violation_rate=m["viol"] / m["steps"], intervention_rate=m["interv"] / m["steps"])

def rule_policy(obs):
    """Rule-based: charge on solar/wind surplus or cheap price, discharge at peak price."""
    soc, price, dem, sol, wind = obs[0], obs[5] * 0.3, obs[2] * 300, obs[3] * 250, obs[4] * 150
    a = 0.0
    if sol + wind > dem: a = 1.0
    elif price >= 0.25: a = -1.0
    elif price <= 0.09 and soc < 0.6: a = 0.5
    return np.array([a, 0.0], np.float32)
