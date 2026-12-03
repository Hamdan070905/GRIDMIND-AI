"""GridMindEnv (Gymnasium API) – corrected accounting (Phase 5 corrected).
Observation (14, float32): 0 soc | 1 temp/limit | 2 demand/500 | 3 solar/peak | 4 wind/rated | 5 price/0.4 | 6 sin(h) | 7 cos(h)
 8 forecast_demand/500 | 9 forecast_renewable | 10 prev_batt | 11 prev_flex | 12 grid_availability | 13 deferred backlog (norm.)
Forecast (8,9): same-hour-yesterday persistence (past data only); zeros if use_forecast=False.
Action (2,[-1,1]): a0 battery +1 charge / -1 discharge at pmax; a1 flexible load <0 defer, >0 recover (<= backlog).
Seeding: reset(seed=k) -> episode seed k. reset() -> fresh episode seed drawn from the env's own np_random (stream seeded by
the constructor seed or by SB3's first explicit seed); drawn seeds lie in [1e6, 2^31) i.e. disjoint from validation/test seeds.
Reward (per step, USD / reward_scale, negated):
 grid = import*price - export*price*export_factor | battery = |P|*dt*deg_cost | unserved = in-step shortfall kWh * w_unserved
 waste = curtailed kWh * w_waste | peak = max(0, import-threshold)*w_peak | flex = |shift|*w_flex + backlog*w_backlog
 final step only: terminal_backlog = deferred kWh left * w_terminal_backlog ; terminal_soc = -(SOC_T-SOC_0)*Cap*mean_price*eff_d
 (stored energy valued at the mean episode import price x discharge efficiency; a lower final SOC is charged, a higher one credited).
Unserved shortfall is never imported, so it is not also in 'grid' (no double counting).
"""
import numpy as np, gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
from sim.config import GridConfig
from sim.generators import generate_series
from sim.battery import Battery
from sim.safety import SafetyLayer
from sim.grid import balance, SCENARIOS

class GridMindEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, cfg=None, use_forecast=True, use_safety=True, seed=0, forecast_mode="persistence", forecaster=None):
        super().__init__()
        self.cfg = cfg or GridConfig(); self.use_forecast = use_forecast; self.use_safety = use_safety
        self.forecast_mode = forecast_mode
        self.forecaster = forecaster
        self.base_seed = seed; self.battery = Battery(self.cfg); self.safety = SafetyLayer(self.cfg)
        self._np_random, _ = seeding.np_random(seed)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.mult = {}; self.scenario_until = -1; self.t = 0; self.episode_seed = None
        self._xgb_preds = None

    def apply_scenario(self, name, duration_steps=12):
        self.mult = dict(SCENARIOS[name]); self.scenario_until = self.t + duration_steps
    def _active(self): return self.t < self.scenario_until
    def _m(self, k, d=1.0): return self.mult.get(k, d) if self._active() else d
    def _cur(self):
        s, t = self.s, min(self.t, self.cfg.steps-1)
        return (s["solar"][t]*self._m("solar"), s["wind"][t]*self._m("wind"), s["demand"][t]*self._m("demand"), s["price"][t]*self._m("price"))
    def _forecast(self, key):
        if self.forecast_mode == "xgboost" and self._xgb_preds is not None and key in self._xgb_preds:
            idx = min(self.t, self.cfg.steps - 1)
            return float(self._xgb_preds[key][idx])
        # Default legacy persistence forecast (same-hour yesterday)
        i = self.t + 1 - 24
        return float(self.s[key][i]) if i >= 0 else float(self.s[key][self.t])
    def _obs(self):
        c = self.cfg; sol, wnd, dem, pr = self._cur(); hod = self.s["hod"][self.t]; fd = fr = 0.0
        if self.use_forecast:
            fd = self._forecast("demand")/500; fr = (self._forecast("solar")+self._forecast("wind"))/(c.solar_peak_kw+c.wind_rated_kw)
        avail = 0.0 if (self._active() and self.mult.get("import_limit", 1) == 0) else 1.0
        o = [self.battery.soc, self.battery.temp/c.temp_limit_c, dem/500, sol/c.solar_peak_kw, wnd/c.wind_rated_kw, pr/0.4,
             np.sin(2*np.pi*hod/24), np.cos(2*np.pi*hod/24), fd, fr, self.prev_b, self.prev_f, avail,
             self.backlog_kwh/max(c.flex_fraction*c.base_demand_kw*4, 1)]
        return np.asarray(o, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)                      # explicit seed re-seeds self.np_random reproducibly
        s = int(seed) if seed is not None else int(self.np_random.integers(1_000_000, 2**31 - 1))
        self.episode_seed = s; self.s = generate_series(self.cfg, s); self.t = 0; self.battery.reset(); self.battery.capacity = self.cfg.batt_capacity_kwh
        self.backlog_kwh = 0.0; self.prev_b = self.prev_f = 0.0; self.mult = {}; self.scenario_until = -1
        self.mean_price = float(self.s["price"].mean())
        self._xgb_preds = None

        if self.forecast_mode == "xgboost":
            if self.forecaster is None:
                from forecast.models import load_forecaster
                self.forecaster = load_forecaster()
            # Generate deterministic burn-in of 48 steps strictly prior to t=0
            from forecast.dataset import extract_features_at_step, BURNIN_STEPS
            import pandas as pd
            class _BurninConfig(GridConfig):
                steps: int = BURNIN_STEPS
            s_burnin = generate_series(_BurninConfig(), (s * 100_003 + 777) % (2**31 - 1))
            s_full = {k: np.concatenate([s_burnin[k], self.s[k]]) for k in ["solar", "wind", "demand", "price", "ambient", "hod"]}
            t_axis = np.arange(len(s_full["demand"])) * self.cfg.dt_h - BURNIN_STEPS * self.cfg.dt_h
            s_full["dow"] = (t_axis // 24) % 7
            s_full["clear_sky"] = np.clip(np.sin(np.pi * (s_full["hod"] - 6) / 12), 0, None)

            rows = [extract_features_at_step(s_full, BURNIN_STEPS + ep_t) for ep_t in range(self.cfg.steps)]
            df_feats = pd.DataFrame(rows)
            self._xgb_preds = self.forecaster.predict_batch(df_feats, clip_to_bounds=True)

        z = lambda: 0.0
        self.stats = dict(import_cost=0., export_rev=0., unserved=0., deferred_remaining=0., curtailed=0., curt_ren=0., curt_avoidable=0.,
                          curt_struct_soc=0., curt_struct_power=0., gen=0., self_cons=0., ren_export=0., peak=0., violations=0, interventions=0,
                          steps=0, reward=0., soc_min=self.battery.soc, soc_max=self.battery.soc, terminal_soc_adj=0.)
        return self._obs(), {}

    def step(self, action):
        c = self.cfg; st = self.stats; a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.battery.capacity = c.batt_capacity_kwh * self._m("batt_capacity")
        sol, wnd, dem, price = self._cur(); gen = sol + wnd; flex_cap = c.flex_fraction * dem
        adj = a[1]*flex_cap if a[1] < 0 else min(a[1]*flex_cap, self.backlog_kwh/c.dt_h)
        self.backlog_kwh -= adj*c.dt_h; load = dem + adj
        imp_lim = c.import_limit_kw*self._m("import_limit"); exp_lim = c.export_limit_kw*self._m("export_limit")
        p_prop = a[0]*c.batt_pmax_kw*self._m("batt_power"); amb = self.s["ambient"][self.t]; reasons = []
        mc_pre = self.battery.max_charge_kw()
        if self.use_safety:
            r = self.safety.validate(p_prop, self.battery, load-gen, imp_lim, exp_lim); p_cmd = r.executed_kw
            st["interventions"] += int(r.intervened); reasons = r.reasons
        else: p_cmd = p_prop
        p_exec = self.battery.step(p_cmd, amb)               # mandatory protection applied inside
        violated = (self.battery.soc > c.soc_max + 1e-6 or self.battery.soc < c.soc_min - 1e-6 or self.battery.temp > c.temp_limit_c)
        b = balance(load, gen, p_exec, imp_lim, exp_lim, c.dt_h); dt = c.dt_h
        import_cost = b["import_kw"]*dt*price; export_rev = b["export_kw"]*dt*price*c.export_price_factor
        deg = abs(p_exec)*dt*c.deg_cost_per_kwh
        # renewable accounting: gen = self_consumed + renewable_export + renewable_curtailed (exact)
        direct = min(gen, load); to_batt = min(gen - direct, max(p_exec, 0.0)); left = gen - direct - to_batt
        curt_kw = b["curtailed_kwh"]/dt; curt_ren = min(curt_kw, left); ren_exp = left - curt_ren
        # curtailment sources (upper-bound estimate of what the controller could have avoided)
        head = max(mc_pre - max(p_exec, 0.0), 0.0) + (self.backlog_kwh/dt if self.backlog_kwh > 0 else 0.0)
        avoid = min(curt_kw, head); rem = curt_kw - avoid
        soc_limited = mc_pre < 0.999*c.batt_pmax_kw*self._m("batt_power")
        terms = dict(grid=import_cost-export_rev, battery=deg, unserved=b["unserved_kwh"]*c.w_unserved, waste=b["curtailed_kwh"]*c.w_waste,
                     peak=max(0.0, b["import_kw"]-c.peak_threshold_kw)*c.w_peak, flex=abs(adj)*dt*c.w_flex + self.backlog_kwh*c.w_backlog,
                     terminal_backlog=0.0, terminal_soc=0.0)
        self.prev_b, self.prev_f = float(a[0]), float(a[1]); self.t += 1; truncated = self.t >= c.steps
        if truncated:
            terms["terminal_backlog"] = self.backlog_kwh*c.w_terminal_backlog; st["deferred_remaining"] = self.backlog_kwh
            terms["terminal_soc"] = -(self.battery.soc - c.soc_init)*c.batt_capacity_kwh*self.mean_price*c.eff_discharge
            st["terminal_soc_adj"] = terms["terminal_soc"]
        reward = -sum(terms.values())/c.reward_scale
        st["import_cost"] += import_cost; st["export_rev"] += export_rev; st["unserved"] += b["unserved_kwh"]; st["curtailed"] += b["curtailed_kwh"]
        st["curt_ren"] += curt_ren*dt; st["curt_avoidable"] += avoid*dt; st["curt_struct_soc"] += rem*dt*soc_limited; st["curt_struct_power"] += rem*dt*(not soc_limited)
        st["gen"] += gen*dt; st["self_cons"] += (direct+to_batt)*dt; st["ren_export"] += ren_exp*dt; st["peak"] = max(st["peak"], b["import_kw"])
        st["violations"] += int(violated); st["steps"] += 1; st["reward"] += reward
        st["soc_min"] = min(st["soc_min"], self.battery.soc); st["soc_max"] = max(st["soc_max"], self.battery.soc)
        obs = np.zeros(14, np.float32) if truncated else self._obs()
        telemetry = dict(t=self.t, solar_kw=sol, wind_kw=wnd, demand_kw=dem, load_kw=load, price=price, soc=self.battery.soc,
                         batt_temp=self.battery.temp, proposed_kw=p_prop, executed_kw=p_exec, import_kw=b["import_kw"], export_kw=b["export_kw"],
                         unserved_kwh=b["unserved_kwh"], curtailed_kwh=b["curtailed_kwh"], reasons=reasons, reward_terms=terms,
                         forecast_mode=self.forecast_mode,
                         predicted_demand_kw=self._forecast("demand") if self.use_forecast else 0.0,
                         predicted_solar_kw=self._forecast("solar") if self.use_forecast else 0.0,
                         predicted_wind_kw=self._forecast("wind") if self.use_forecast else 0.0,
                         predicted_renewable_kw=(self._forecast("solar") + self._forecast("wind")) if self.use_forecast else 0.0,
                         predicted_price=float(self._xgb_preds["price"][min(self.t-1, self.cfg.steps-1)]) if (self.forecast_mode == "xgboost" and self._xgb_preds is not None) else (float(self.s["price"][self.t - 23]) if self.t >= 23 else float(self.s["price"][self.t-1])))
        info = dict(telemetry=telemetry, episode_stats=dict(st))
        return obs, float(reward), False, truncated, info

    def summary(self):
        s = self.stats; c = self.cfg; deg = self.battery.degradation_cost; n = max(s["steps"], 1)
        return dict(cost_usd=s["import_cost"]-s["export_rev"]+deg+s["terminal_soc_adj"], import_cost_usd=s["import_cost"], export_revenue_usd=s["export_rev"],
                    battery_degradation_usd=deg, terminal_soc_adj_usd=s["terminal_soc_adj"], unserved_kwh=s["unserved"], deferred_remaining_kwh=s["deferred_remaining"],
                    renewable_gen_kwh=s["gen"], self_consumption_kwh=s["self_cons"], renewable_export_kwh=s["ren_export"], renewable_curtailed_kwh=s["curt_ren"],
                    renewable_utilization=(s["gen"]-s["curt_ren"])/max(s["gen"], 1e-9), curtailed_kwh=s["curtailed"], curtail_avoidable_kwh=s["curt_avoidable"],
                    curtail_structural_soc_full_kwh=s["curt_struct_soc"], curtail_structural_power_limited_kwh=s["curt_struct_power"],
                    peak_import_kw=s["peak"], throughput_kwh=self.battery.throughput_kwh, equivalent_full_cycles=self.battery.throughput_kwh/(2*c.batt_capacity_kwh),
                    soc_min=s["soc_min"], soc_max=s["soc_max"], terminal_soc=self.battery.soc, reward=s["reward"],
                    violation_rate=s["violations"]/n, intervention_rate=s["interventions"]/n)
