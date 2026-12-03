from .config import GridConfig

class Battery:
    """p_kw > 0 CHARGE (draws from bus); p_kw < 0 DISCHARGE (supplies bus). AC-side power."""
    def __init__(self, cfg: GridConfig):
        self.cfg = cfg; self.capacity = cfg.batt_capacity_kwh; self.reset()
    def reset(self):
        self.soc = self.cfg.soc_init; self.temp = 25.0; self.throughput_kwh = 0.0; self.degradation_cost = 0.0
    def max_charge_kw(self):
        c = self.cfg
        return min(c.batt_pmax_kw, (c.soc_max - self.soc) * self.capacity / (c.eff_charge * c.dt_h))
    def max_discharge_kw(self):
        c = self.cfg
        return min(c.batt_pmax_kw, (self.soc - c.soc_min) * self.capacity * c.eff_discharge / c.dt_h)
    def step(self, p_kw, ambient):
        """MANDATORY protection always applied: power limit, thermal trip, BMS SOC window [soc_hard_min, soc_hard_max]."""
        c = self.cfg
        if self.temp >= c.temp_trip_c: p_kw = 0.0
        p_kw = max(-c.batt_pmax_kw, min(c.batt_pmax_kw, p_kw))
        d_e = p_kw * c.eff_charge * c.dt_h if p_kw >= 0 else p_kw * c.dt_h / c.eff_discharge
        new = self.soc + d_e / self.capacity
        lo, hi = min(c.soc_hard_min, self.soc), max(c.soc_hard_max, self.soc)
        if new > hi or new < lo:
            new = min(max(new, lo), hi); d_e = (new - self.soc) * self.capacity
            p_kw = d_e / (c.eff_charge * c.dt_h) if d_e >= 0 else d_e * c.eff_discharge / c.dt_h
        self.soc = new
        e = abs(p_kw) * c.dt_h; self.throughput_kwh += e; self.degradation_cost += e * c.deg_cost_per_kwh
        self.temp += 6.0 * (abs(p_kw) / c.batt_pmax_kw) ** 2 * c.dt_h - 0.15 * (self.temp - ambient) * c.dt_h
        return p_kw
