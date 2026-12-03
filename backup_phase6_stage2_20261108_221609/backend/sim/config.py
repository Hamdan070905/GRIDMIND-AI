"""Central, documented configuration. Units: kW, kWh, hours, USD, degC."""
from dataclasses import dataclass

@dataclass
class GridConfig:
    dt_h: float = 1.0                # timestep (hours)
    episode_days: int = 7
    solar_peak_kw: float = 400.0
    wind_rated_kw: float = 300.0
    base_demand_kw: float = 250.0
    flex_fraction: float = 0.20      # share of demand that is shiftable
    batt_capacity_kwh: float = 500.0
    batt_pmax_kw: float = 150.0
    eff_charge: float = 0.95
    eff_discharge: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    temp_limit_c: float = 45.0
    # Mandatory equipment protection (ALWAYS on, independent of the optional shield)
    soc_hard_min: float = 0.05       # BMS cutoff
    soc_hard_max: float = 0.95
    temp_trip_c: float = 55.0        # thermal trip
    # Degradation cost = capex / (2 * cycle_life * DoD)  [ASSUMPTIONS, illustrative, not measured]
    batt_capex_per_kwh: float = 250.0
    batt_cycle_life: float = 4000.0
    batt_dod: float = 0.8
    deg_cost_per_kwh: float = -1.0   # USD per kWh AC throughput; <0 => derived from the 3 assumptions above
    import_limit_kw: float = 400.0
    export_limit_kw: float = 300.0
    export_price_factor: float = 0.8
    w_unserved: float = 10.0         # USD/kWh
    w_waste: float = 0.02            # USD/kWh curtailed
    w_peak: float = 0.05             # USD per kW above threshold
    peak_threshold_kw: float = 250.0
    w_flex: float = 0.01             # USD per kWh shifted
    w_backlog: float = 0.005         # USD per kWh deferred per step
    reward_scale: float = 50.0
    w_terminal_backlog: float = 10.0 # USD/kWh of deferred load never delivered (= w_unserved: undelivered energy is unserved)

    def __post_init__(self):
        if self.deg_cost_per_kwh < 0:
            self.deg_cost_per_kwh = self.batt_capex_per_kwh / (2 * self.batt_cycle_life * self.batt_dod)

    @property
    def steps(self): return int(self.episode_days * 24 / self.dt_h)
