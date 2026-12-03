"""Energy balance: load + battery_charge = generation + import - export (+unserved, -curtailed)."""
def balance(load_kw, gen_kw, batt_kw, import_limit, export_limit, dt_h):
    net = load_kw + batt_kw - gen_kw
    if net >= 0:
        imp = min(net, import_limit); unserved = net - imp; exp = curt = 0.0
    else:
        exp = min(-net, export_limit); curt = -net - exp; imp = unserved = 0.0
    return dict(import_kw=imp, export_kw=exp, unserved_kwh=unserved*dt_h, curtailed_kwh=curt*dt_h)

SCENARIOS = {
  "solar_failure":    dict(solar=0.0),
  "wind_reduction":   dict(wind=0.3),
  "demand_surge":     dict(demand=1.4),
  "price_spike":      dict(price=3.0),
  "battery_reduction":dict(batt_power=0.5),
  "grid_outage":      dict(import_limit=0.0, export_limit=0.0),
  "high_demand_week": dict(demand=1.3),
  "low_renewable_week": dict(solar=0.5, wind=0.5),
  "battery_capacity_reduction": dict(batt_capacity=0.5),
  "combined_disturbance": dict(demand=1.25, solar=0.5, wind=0.5),
  "extreme_weather":  dict(solar=0.4, wind=0.2, demand=1.25),
}
