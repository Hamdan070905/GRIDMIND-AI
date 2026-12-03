# Phase 5b PPO Training Improvement and Recovery Research Report

*(Auto-generated from empirical evaluation metrics; no fabricated values)*

## 1. Experimental Configuration & Safeguards
- **Data**: Synthetic weekly series (168 h, dt=1 h); plant physics specified in `sim/config.py`.
- **Disjoint Seed Partitioning**:
  - Training episodes: fresh random seeds drawn dynamically from `[1_000_000, 2^31)` per episode.
  - Fixed Training seeds: [11, 22, 33]
  - Validation seeds (checkpoint selection only): [5000, 5001, 5002, 5003, 5004] (n=5)
  - Test seeds (unseen final evaluation): 100-119 (n=20)
  - Scenario stress seeds: 100-109 (n=10)
- **Normalization**: Observation normalization via `VecNormalize` (running statistics frozen during validation and test rollouts; no test-set data leakage).
- **Run Status & Contamination Safeguard**: Incomplete runs (such as earlier contaminated runs <50k steps) are strictly filtered out.
- **Policy Collapse Monitoring**: Diagnostics recorded action variance, battery inactivity (|a0| < 0.05), and saturation.

## 2. Completed Phase 5b Training Runs

| run_id                 | status    |   timesteps_completed | device   |   wall_seconds |   best_validation_reward |   last_train_episode_reward_mean |
|:-----------------------|:----------|----------------------:|:---------|---------------:|-------------------------:|---------------------------------:|
| ppo_forecast_safe_ts11 | COMPLETED |               1001472 | cpu      |          339.1 |                 -39.8822 |                         -38.3366 |
| ppo_forecast_safe_ts22 | COMPLETED |               1001472 | cpu      |          339.5 |                 -38.209  |                         -33.7718 |
| ppo_forecast_safe_ts33 | COMPLETED |               1001472 | cpu      |          333.9 |                 -43.6801 |                         -41.5369 |
| ppo_forecast_ts11      | COMPLETED |               1001472 | cpu      |          331.5 |                 -39.2301 |                         -36.9737 |
| ppo_forecast_ts22      | COMPLETED |               1001472 | cpu      |          329.9 |                 -38.7431 |                         -33.914  |
| ppo_forecast_ts33      | COMPLETED |               1001472 | cpu      |          334.4 |                 -37.4545 |                         -33.5649 |
| ppo_safe_ts11          | COMPLETED |               1001472 | cpu      |          980.4 |                 -37.9413 |                         -36.4999 |
| ppo_safe_ts22          | COMPLETED |               1001472 | cpu      |          358.1 |                 -39.9395 |                         -34.8886 |
| ppo_safe_ts33          | COMPLETED |               1001472 | cpu      |          448.7 |                 -39.5504 |                         -35.7813 |
| ppo_ts11               | COMPLETED |               1001472 | cpu      |          343.4 |                 -37.4529 |                         -35.1058 |
| ppo_ts22               | COMPLETED |               1001472 | cpu      |          327.3 |                 -39.2446 |                         -34.2215 |
| ppo_ts33               | COMPLETED |               1001472 | cpu      |          475.2 |                 -39.0764 |                         -35.5833 |

## 3. Test Evaluation Summary (mean ± std across 20 unseen test weeks)
| Controller | cost_usd | import_cost_usd | export_revenue_usd | unserved_kwh | deferred_remaining_kwh | self_consumption_kwh | renewable_export_kwh | renewable_curtailed_kwh | renewable_utilization | peak_import_kw | battery_degradation_usd | throughput_kwh | equivalent_full_cycles | soc_min | soc_max | terminal_soc | violation_rate | intervention_rate | reward |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_based_shield | 1719.950 ± 922.371 | 2442.642 ± 515.961 | 925.193 ± 415.783 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19715.079 ± 3502.530 | 6162.486 ± 2756.751 | 315.941 ± 397.008 | 0.990 ± 0.012 | 335.854 ± 13.316 | 204.624 ± 12.596 | 5238.383 ± 322.460 | 5.238 ± 0.322 | 0.100 ± 0.000 | 0.900 ± 0.000 | 0.527 ± 0.000 | 0.000 ± 0.000 | 0.344 ± 0.081 | -35.218 ± 18.533 |
| rule_based_noshield | 1701.406 ± 922.312 | 2361.927 ± 510.921 | 888.947 ± 418.835 | 0.000 ± 0.000 | 0.000 ± 0.000 | 20003.243 ± 3496.547 | 5875.072 ± 2755.136 | 315.191 ± 397.091 | 0.990 ± 0.012 | 335.854 ± 13.316 | 226.689 ± 15.152 | 5803.230 ± 387.902 | 5.803 ± 0.388 | 0.050 ± 0.000 | 0.950 ± 0.000 | 0.477 ± 0.000 | 0.383 ± 0.087 | 0.000 ± 0.000 | -34.846 ± 18.532 |
| ppo | 1598.563 ± 907.630 | 2368.701 ± 489.036 | 1047.343 ± 436.058 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19116.858 ± 3547.960 | 6762.081 ± 2610.261 | 314.567 ± 387.901 | 0.990 ± 0.011 | 337.212 ± 12.665 | 242.481 ± 4.795 | 6207.510 ± 122.761 | 6.208 ± 0.123 | 0.050 ± 0.000 | 0.950 ± 0.000 | 0.050 ± 0.002 | 0.762 ± 0.023 | 0.000 ± 0.000 | -33.081 ± 18.211 |
| ppo_forecast | 1574.359 ± 905.986 | 2372.562 ± 478.963 | 1063.751 ± 441.544 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19106.928 ± 3546.687 | 6769.958 ± 2611.787 | 316.620 ± 391.136 | 0.990 ± 0.011 | 341.576 ± 12.574 | 243.657 ± 5.310 | 6237.622 ± 135.943 | 6.238 ± 0.136 | 0.050 ± 0.000 | 0.950 ± 0.000 | 0.217 ± 0.267 | 0.777 ± 0.010 | 0.000 ± 0.000 | -32.813 ± 18.202 |
| ppo_safe | 1623.740 ± 906.626 | 2424.577 ± 494.495 | 1049.221 ± 429.355 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19069.417 ± 3527.830 | 6807.101 ± 2626.982 | 316.988 ± 391.609 | 0.990 ± 0.011 | 335.005 ± 17.368 | 218.380 ± 5.879 | 5590.532 ± 150.502 | 5.591 ± 0.151 | 0.100 ± 0.000 | 0.900 ± 0.000 | 0.111 ± 0.020 | 0.000 ± 0.000 | 0.741 ± 0.048 | -33.548 ± 18.169 |
| ppo_forecast_safe | 1800.668 ± 938.278 | 2673.860 ± 598.364 | 1012.644 ± 409.971 | 0.000 ± 0.000 | 4.071 ± 5.944 | 19028.616 ± 3470.370 | 6850.463 ± 2694.699 | 314.428 ± 387.635 | 0.990 ± 0.011 | 327.112 ± 23.437 | 111.294 ± 97.381 | 2849.131 ± 2492.964 | 2.849 ± 2.493 | 0.135 ± 0.051 | 0.747 ± 0.196 | 0.135 ± 0.051 | 0.000 ± 0.000 | 0.530 ± 0.366 | -37.870 ± 18.770 |

### Spread Across Independent Training Seeds (Operating Cost in USD)
- **ppo**: Per-seed cost means [1515.15, 1644.9, 1635.64] (std: 72.39 USD)
- **ppo_forecast**: Per-seed cost means [1634.89, 1591.54, 1496.64] (std: 70.71 USD)
- **ppo_safe**: Per-seed cost means [1515.63, 1684.28, 1671.31] (std: 93.85 USD)
- **ppo_forecast_safe**: Per-seed cost means [1975.6, 1538.94, 1887.46] (std: 230.91 USD)

## 4. Paired Comparisons (Versus Shielded Rule-Based Baseline)
| Comparison | Metric | Mean Diff | First Lower (Better) | Wilcoxon p |
|---|---|---|---|---|
| ppo vs rule_based_shield | cost_usd | -121.387 | 20/20 | 0.0000 |
| ppo vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| ppo vs rule_based_shield | peak_import_kw | +1.358 | 9/20 | 0.7562 |
| ppo vs rule_based_shield | battery_degradation_usd | +37.857 | 0/20 | 0.0000 |
| ppo vs rule_based_shield | violation_rate | +0.762 | 0/20 | 0.0001 |
| ppo vs rule_based_shield | reward | +2.137 | 0/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | cost_usd | -145.591 | 20/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_forecast vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_forecast vs rule_based_shield | peak_import_kw | +5.723 | 7/20 | 0.0826 |
| ppo_forecast vs rule_based_shield | battery_degradation_usd | +39.033 | 0/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | violation_rate | +0.777 | 0/20 | 0.0001 |
| ppo_forecast vs rule_based_shield | reward | +2.405 | 0/20 | 0.0000 |
| ppo_safe vs rule_based_shield | cost_usd | -96.210 | 20/20 | 0.0000 |
| ppo_safe vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_safe vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_safe vs rule_based_shield | peak_import_kw | -0.848 | 10/20 | 0.9273 |
| ppo_safe vs rule_based_shield | battery_degradation_usd | +13.756 | 5/20 | 0.0003 |
| ppo_safe vs rule_based_shield | violation_rate | +0.000 | 0/20 | 1.0000 |
| ppo_safe vs rule_based_shield | reward | +1.670 | 0/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | cost_usd | +80.717 | 0/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_forecast_safe vs rule_based_shield | deferred_remaining_kwh | +4.071 | 0/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | peak_import_kw | -8.742 | 15/20 | 0.0172 |
| ppo_forecast_safe vs rule_based_shield | battery_degradation_usd | -93.330 | 20/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | violation_rate | +0.000 | 0/20 | 1.0000 |
| ppo_forecast_safe vs rule_based_shield | reward | -2.652 | 20/20 | 0.0000 |
| rule_based_noshield vs rule_based_shield | cost_usd | -18.544 | 20/20 | 0.0000 |
| rule_based_noshield vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| rule_based_noshield vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| rule_based_noshield vs rule_based_shield | peak_import_kw | +0.000 | 0/20 | 1.0000 |
| rule_based_noshield vs rule_based_shield | battery_degradation_usd | +22.064 | 0/20 | 0.0001 |
| rule_based_noshield vs rule_based_shield | violation_rate | +0.383 | 0/20 | 0.0001 |
| rule_based_noshield vs rule_based_shield | reward | +0.372 | 0/20 | 0.0000 |

## 5. Ablation Analysis
| Ablation Component | Comparison | Metric | Mean Diff | First Lower | Wilcoxon p |
|---|---|---|---|---|---|
| Forecast Effect (No Shield) | ppo_forecast vs ppo | cost_usd | -24.204 | 20/20 | 0.0000 |
| Forecast Effect (No Shield) | ppo_forecast vs ppo | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| Forecast Effect (No Shield) | ppo_forecast vs ppo | peak_import_kw | +4.365 | 5/20 | 0.0049 |
| Forecast Effect (No Shield) | ppo_forecast vs ppo | violation_rate | +0.015 | 0/20 | 0.0001 |
| Forecast Effect (No Shield) | ppo_forecast vs ppo | reward | +0.268 | 0/20 | 0.0000 |
| Forecast Effect (With Shield) | ppo_forecast_safe vs ppo_safe | cost_usd | +176.927 | 0/20 | 0.0000 |
| Forecast Effect (With Shield) | ppo_forecast_safe vs ppo_safe | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| Forecast Effect (With Shield) | ppo_forecast_safe vs ppo_safe | peak_import_kw | -7.893 | 18/20 | 0.0012 |
| Forecast Effect (With Shield) | ppo_forecast_safe vs ppo_safe | violation_rate | +0.000 | 0/20 | 1.0000 |
| Forecast Effect (With Shield) | ppo_forecast_safe vs ppo_safe | reward | -4.321 | 20/20 | 0.0000 |
| Safety Shield Effect (No Forecast) | ppo_safe vs ppo | cost_usd | +25.177 | 0/20 | 0.0000 |
| Safety Shield Effect (No Forecast) | ppo_safe vs ppo | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| Safety Shield Effect (No Forecast) | ppo_safe vs ppo | peak_import_kw | -2.206 | 14/20 | 0.0136 |
| Safety Shield Effect (No Forecast) | ppo_safe vs ppo | violation_rate | -0.762 | 20/20 | 0.0001 |
| Safety Shield Effect (No Forecast) | ppo_safe vs ppo | reward | -0.467 | 20/20 | 0.0000 |
| Safety Shield Effect (With Forecast) | ppo_forecast_safe vs ppo_forecast | cost_usd | +226.308 | 0/20 | 0.0000 |
| Safety Shield Effect (With Forecast) | ppo_forecast_safe vs ppo_forecast | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| Safety Shield Effect (With Forecast) | ppo_forecast_safe vs ppo_forecast | peak_import_kw | -14.464 | 18/20 | 0.0000 |
| Safety Shield Effect (With Forecast) | ppo_forecast_safe vs ppo_forecast | violation_rate | -0.777 | 20/20 | 0.0001 |
| Safety Shield Effect (With Forecast) | ppo_forecast_safe vs ppo_forecast | reward | -5.056 | 20/20 | 0.0000 |

## 6. Scenario robustness (mean cost USD / unserved kWh / violation rate; n=10 weeks each)
| scenario | rule_based_shield | rule_based_noshield | ppo | ppo_forecast | ppo_safe | ppo_forecast_safe |
|---|---|---|---|---|---|---|
| battery_capacity_reduction | 2052.5 / 0.00 / 0.000 | 2044.8 / 0.00 / 0.452 | 2016.3 / 0.00 / 0.868 | 1966.4 / 0.00 / 0.882 | 2021.1 / 0.00 / 0.000 | 2095.6 / 0.00 / 0.000 |
| combined_disturbance | 5410.0 / 0.00 / 0.000 | 5404.2 / 13.47 / 0.132 | 5267.0 / 3.76 / 0.747 | 5252.4 / 8.26 / 0.739 | 5305.4 / 2.41 / 0.000 | 5462.6 / 4.01 / 0.000 |
| high_demand_week | 3680.1 / 0.70 / 0.000 | 3660.1 / 34.96 / 0.285 | 3425.3 / 2.62 / 0.792 | 3513.9 / 18.55 / 0.774 | 3640.1 / 6.83 / 0.000 | 3768.7 / 15.02 / 0.000 |
| low_renewable_week | 3857.9 / 0.00 / 0.000 | 3853.5 / 0.00 / 0.142 | 3706.6 / 0.00 / 0.762 | 3681.1 / 0.00 / 0.779 | 3728.7 / 0.00 / 0.000 | 3911.3 / 0.00 / 0.000 |
| price_spike | 2312.0 / 0.00 / 0.000 | 2271.5 / 0.00 / 0.383 | 2109.6 / 0.00 / 0.762 | 2054.4 / 0.00 / 0.777 | 2139.4 / 0.00 / 0.000 | 2464.6 / 0.00 / 0.000 |
| solar_disruption | 2595.5 / 0.00 / 0.000 | 2579.5 / 0.00 / 0.343 | 2466.0 / 0.00 / 0.761 | 2442.8 / 0.00 / 0.776 | 2494.4 / 0.00 / 0.000 | 2666.1 / 0.00 / 0.000 |
| wind_disruption | 2315.5 / 0.00 / 0.000 | 2297.7 / 0.00 / 0.333 | 2195.4 / 0.00 / 0.761 | 2172.9 / 0.00 / 0.778 | 2218.3 / 0.00 / 0.000 | 2394.8 / 0.00 / 0.000 |

## 7. Key Findings & Research Conclusions
- **Lowest Cost Controller with Zero Safety Violations**: **ppo_safe** ($1623.74 USD).
- **ppo vs rule_based_shield**: Cost diff = -121.39 USD (lower cost on 20/20 test weeks, p=0.0000). -> *Statistically significant cost improvement*
- **ppo_forecast vs rule_based_shield**: Cost diff = -145.59 USD (lower cost on 20/20 test weeks, p=0.0000). -> *Statistically significant cost improvement*
- **ppo_safe vs rule_based_shield**: Cost diff = -96.21 USD (lower cost on 20/20 test weeks, p=0.0000). -> *Statistically significant cost improvement*
- **ppo_forecast_safe vs rule_based_shield**: Cost diff = +80.72 USD (lower cost on 0/20 test weeks, p=0.0000). -> *No statistically significant cost advantage*

## 8. Limitations & Methodology Transparency
Limitations
- Synthetic data and a simplified plant; results do not transfer to real grids without validation.
- Evaluation is conducted purely on high-fidelity simulation and synthetic load/weather profiles.
- Observations use persistence forecasting; Phase 6 introduces real ML-based forecast models.
- Normalization stats were frozen during all test rollouts to prevent optimistic bias.
- Statistical unit of analysis: Evaluation rollouts on unseen test weeks for a single trained model are repeated measurements over test conditions; they are NOT treated as independent training seeds. Paired tests (e.g. Wilcoxon across test weeks) aggregate predictions per test seed across independent training seeds (11, 22, 33) to prevent pseudo-replication.