"""SYNTHETIC physically-plausible time series (not real measured data). Deterministic per seed."""
import numpy as np
from .config import GridConfig

def _ar1(rng, n, phi, sigma):
    x = np.zeros(n)
    for i in range(1, n): x[i] = phi * x[i-1] + rng.normal(0, sigma)
    return x

def generate_series(cfg: GridConfig, seed: int):
    rng = np.random.default_rng(seed)
    n = cfg.steps; t = np.arange(n) * cfg.dt_h; hod = t % 24; dow = (t // 24) % 7
    clear = np.clip(np.sin(np.pi * (hod - 6) / 12), 0, None)
    cloud = np.clip(0.75 + _ar1(rng, n, 0.9, 0.12), 0.1, 1.0)
    solar = cfg.solar_peak_kw * clear * cloud
    v = np.clip(7.0 + _ar1(rng, n, 0.95, 1.0), 0, 30)      # wind speed m/s
    frac = np.where(v < 3, 0, np.where(v < 12, ((v - 3) / 9) ** 3, np.where(v < 25, 1.0, 0)))
    wind = cfg.wind_rated_kw * frac
    prof = 0.75 + 0.25*np.exp(-((hod-8)/2.5)**2) + 0.45*np.exp(-((hod-19)/3)**2)
    demand = cfg.base_demand_kw * prof * np.where(dow >= 5, 0.9, 1.0) * (1 + rng.normal(0, 0.04, n))
    price = np.where((hod >= 17) & (hod < 21), 0.30, np.where((hod >= 7) & (hod < 17), 0.18, 0.09))
    price = np.clip(price * (1 + rng.normal(0, 0.05, n)), 0.03, None)
    amb = 20 + 8*np.sin(2*np.pi*(hod-9)/24)
    return dict(solar=solar, wind=wind, demand=np.clip(demand, 50, None), price=price, ambient=amb, hod=hod)
