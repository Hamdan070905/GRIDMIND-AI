"""Independent action-validation layer. Does NOT rely on reward penalties."""
from dataclasses import dataclass, field
from .config import GridConfig

@dataclass
class SafetyResult:
    proposed_kw: float; executed_kw: float; reasons: list = field(default_factory=list)
    @property
    def intervened(self): return bool(self.reasons)

class SafetyLayer:
    def __init__(self, cfg: GridConfig): self.cfg = cfg
    def validate(self, p_kw, battery, net_load_kw, import_limit_kw, export_limit_kw):
        """net_load_kw = load - generation (before battery)."""
        c = self.cfg; p = p_kw; why = []
        if p > c.batt_pmax_kw: p = c.batt_pmax_kw; why.append("power_limit_charge")
        if p < -c.batt_pmax_kw: p = -c.batt_pmax_kw; why.append("power_limit_discharge")
        mc, md = battery.max_charge_kw(), battery.max_discharge_kw()
        if p > mc: p = max(mc, 0.0); why.append("soc_max_overcharge")
        if p < -md: p = -max(md, 0.0); why.append("soc_min_overdischarge")
        if battery.temp >= c.temp_limit_c and p != 0: p = 0.0; why.append("temperature_limit")
        net = net_load_kw + p
        if net > import_limit_kw and p > 0:
            p2 = max(import_limit_kw - net_load_kw, 0.0)
            if p2 < p: p = p2; why.append("grid_import_limit")
        if -net > export_limit_kw and p < 0:
            p2 = min(-(export_limit_kw + net_load_kw), 0.0)
            if p2 > p: p = p2; why.append("grid_export_limit")
        return SafetyResult(p_kw, p, why)
