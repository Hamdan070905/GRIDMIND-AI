# Phase 5 corrected research report (auto-generated from CSVs; no hand-entered numbers)

## 1. Experimental configuration
- Data: SYNTHETIC weekly (168 h, dt=1 h) series; simulation only, no real-world deployment. Defaults in `sim/config.py` (degradation cost derived from ASSUMED capex $250/kWh, 4000 cycles, DoD 0.8).
- Training seeds [11, 22, 33] (training weeks drawn fresh each episode from [1e6, 2^31)); validation seeds [5000, 5001, 5002, 5003, 5004] (best checkpoint chosen on mean reward over these 5 weeks); test seeds 100-119 (n=20); scenario seeds 100-109.
- Variants: ppo (no forecast, no optional shield), ppo_forecast, ppo_safe, ppo_forecast_safe. Mandatory protection (power limit, BMS SOC 5-95%, thermal trip 55C) is ALWAYS on; the optional shield adds the 10-90% SOC window, 45C limit and grid-limit checks.
- Forecast = same-hour-yesterday persistence (past data only), NOT XGBoost (Phase 6).
- Violation = SOC outside 10-90% or temperature >45C after a step. Terminal SOC is valued at mean episode price x discharge efficiency; deferred load left at the end is penalised at the unserved-energy weight.

## 2. Training runs
| run_id                 |   timesteps | device   |   wall_seconds |   best_validation_reward |   last_train_episode_reward_mean |
|:-----------------------|------------:|:---------|---------------:|-------------------------:|---------------------------------:|
| ppo_forecast_safe_ts11 |         512 | cpu      |            2.1 |                 -45.4877 |                        -106.427  |
| ppo_forecast_safe_ts22 |      200000 | cpu      |           57.9 |                 -40.2988 |                         -37.6704 |
| ppo_forecast_safe_ts33 |      200000 | cpu      |           56.9 |                 -45.589  |                         -43.3142 |
| ppo_forecast_ts11      |      200000 | cpu      |           55.3 |                 -45.761  |                         -44.3763 |
| ppo_forecast_ts22      |      200000 | cpu      |           55.6 |                 -43.3401 |                         -38.4123 |
| ppo_forecast_ts33      |      200000 | cpu      |           55.1 |                 -39.9305 |                         -38.6437 |
| ppo_safe_ts11          |      200000 | cpu      |           55.9 |                 -45.7047 |                         -43.3481 |
| ppo_safe_ts22          |      200000 | cpu      |           58.2 |                 -40.4129 |                         -35.2126 |
| ppo_safe_ts33          |      200000 | cpu      |           62.8 |                 -45.6084 |                         -40.8513 |
| ppo_ts11               |      200000 | cpu      |           62.3 |                 -45.761  |                         -43.6434 |
| ppo_ts22               |      200000 | cpu      |           55.8 |                 -43.2666 |                         -37.1709 |
| ppo_ts33               |      200000 | cpu      |           55.9 |                 -40.1719 |                         -37.4346 |

## 3. Test results (mean ± std over all test episodes; PPO rows pool 3 training seeds x 20 weeks)
| controller | cost_usd | import_cost_usd | export_revenue_usd | unserved_kwh | deferred_remaining_kwh | self_consumption_kwh | renewable_export_kwh | renewable_curtailed_kwh | renewable_utilization | peak_import_kw | battery_degradation_usd | throughput_kwh | equivalent_full_cycles | soc_min | soc_max | terminal_soc | violation_rate | intervention_rate | reward |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_based_shield | 1719.950 ± 922.371 | 2442.642 ± 515.961 | 925.193 ± 415.783 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19715.079 ± 3502.530 | 6162.486 ± 2756.751 | 315.941 ± 397.008 | 0.990 ± 0.012 | 335.854 ± 13.316 | 204.624 ± 12.596 | 5238.383 ± 322.460 | 5.238 ± 0.322 | 0.100 ± 0.000 | 0.900 ± 0.000 | 0.527 ± 0.000 | 0.000 ± 0.000 | 0.344 ± 0.081 | -35.218 ± 18.533 |
| rule_based_noshield | 1701.406 ± 922.312 | 2361.927 ± 510.921 | 888.947 ± 418.835 | 0.000 ± 0.000 | 0.000 ± 0.000 | 20003.243 ± 3496.547 | 5875.072 ± 2755.136 | 315.191 ± 397.091 | 0.990 ± 0.012 | 335.854 ± 13.316 | 226.689 ± 15.152 | 5803.230 ± 387.902 | 5.803 ± 0.388 | 0.050 ± 0.000 | 0.950 ± 0.000 | 0.477 ± 0.000 | 0.383 ± 0.087 | 0.000 ± 0.000 | -34.846 ± 18.532 |
| ppo | 1831.003 ± 925.965 | 2631.395 ± 572.184 | 1007.480 ± 405.986 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19056.345 ± 3496.362 | 6821.220 ± 2668.389 | 315.941 ± 390.221 | 0.990 ± 0.011 | 328.145 ± 33.495 | 172.341 ± 116.939 | 4411.921 ± 2993.627 | 4.412 ± 2.994 | 0.050 ± 0.000 | 0.800 ± 0.214 | 0.050 ± 0.000 | 0.834 ± 0.115 | 0.000 ± 0.000 | -37.351 ± 18.550 |
| ppo_forecast | 1840.036 ± 927.027 | 2553.656 ± 597.748 | 918.468 ± 421.393 | 0.000 ± 0.000 | 0.000 ± 0.000 | 19655.034 ± 3645.242 | 6239.272 ± 2820.840 | 299.200 ± 372.434 | 0.991 ± 0.011 | 313.242 ± 41.638 | 170.103 ± 115.417 | 4354.626 ± 2954.684 | 4.355 ± 2.955 | 0.050 ± 0.000 | 0.800 ± 0.214 | 0.050 ± 0.000 | 0.802 ± 0.138 | 0.000 ± 0.000 | -37.358 ± 18.524 |
| ppo_safe | 1886.183 ± 925.732 | 2772.024 ± 586.066 | 997.200 ± 392.349 | 0.000 ± 0.000 | 0.000 ± 0.000 | 18911.946 ± 3403.667 | 6966.152 ± 2753.619 | 315.408 ± 389.236 | 0.990 ± 0.011 | 319.739 ± 25.506 | 80.474 ± 104.099 | 2060.137 ± 2664.927 | 2.060 ± 2.665 | 0.100 ± 0.000 | 0.633 ± 0.190 | 0.100 ± 0.000 | 0.000 ± 0.000 | 0.896 ± 0.109 | -38.384 ± 18.525 |
| ppo_forecast_safe | 1881.256 ± 925.910 | 2781.932 ± 591.174 | 993.508 ± 392.089 | 0.000 ± 0.000 | 0.001 ± 0.008 | 18936.968 ± 3409.135 | 6942.266 ± 2748.421 | 314.272 ± 388.501 | 0.990 ± 0.011 | 319.995 ± 25.124 | 80.036 ± 104.412 | 2048.914 ± 2672.956 | 2.049 ± 2.673 | 0.233 ± 0.190 | 0.734 ± 0.172 | 0.334 ± 0.334 | 0.000 ± 0.000 | 0.563 ± 0.411 | -38.279 ± 18.534 |

### Between-training-seed spread of mean cost (USD)
- ppo: per-training-seed means [1991.8, 1844.2, 1657.1] (std 167.8)
- ppo_forecast: per-training-seed means [1991.8, 1866.6, 1661.7] (std 166.6)
- ppo_safe: per-training-seed means [1989.2, 1685.2, 1984.1] (std 174.1)
- ppo_forecast_safe: per-training-seed means [1976.5, 1684.1, 1983.2] (std 170.8)

## 4. Paired comparisons (per-test-seed means; diff = first minus second; 'lower' = first has lower value; Wilcoxon p)
| comparison | metric | mean diff | first lower on | p |
|---|---|---|---|---|
| ppo vs rule_based_shield | cost_usd | +111.053 | 0/20 | 0.0000 |
| ppo vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| ppo vs rule_based_shield | peak_import_kw | -7.708 | 12/20 | 0.0897 |
| ppo vs rule_based_shield | battery_degradation_usd | -32.284 | 20/20 | 0.0000 |
| ppo vs rule_based_shield | violation_rate | +0.834 | 0/20 | 0.0001 |
| ppo vs rule_based_shield | reward | -2.133 | 20/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | cost_usd | +120.086 | 0/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_forecast vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_forecast vs rule_based_shield | peak_import_kw | -22.611 | 19/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | battery_degradation_usd | -34.522 | 20/20 | 0.0000 |
| ppo_forecast vs rule_based_shield | violation_rate | +0.802 | 0/20 | 0.0001 |
| ppo_forecast vs rule_based_shield | reward | -2.140 | 20/20 | 0.0000 |
| ppo_safe vs rule_based_shield | cost_usd | +166.233 | 0/20 | 0.0000 |
| ppo_safe vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_safe vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_safe vs rule_based_shield | peak_import_kw | -16.115 | 17/20 | 0.0001 |
| ppo_safe vs rule_based_shield | battery_degradation_usd | -124.150 | 20/20 | 0.0001 |
| ppo_safe vs rule_based_shield | violation_rate | +0.000 | 0/20 | 1.0000 |
| ppo_safe vs rule_based_shield | reward | -3.166 | 20/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | cost_usd | +161.306 | 0/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| ppo_forecast_safe vs rule_based_shield | deferred_remaining_kwh | +0.001 | 0/20 | 0.1797 |
| ppo_forecast_safe vs rule_based_shield | peak_import_kw | -15.859 | 17/20 | 0.0001 |
| ppo_forecast_safe vs rule_based_shield | battery_degradation_usd | -124.589 | 20/20 | 0.0000 |
| ppo_forecast_safe vs rule_based_shield | violation_rate | +0.000 | 0/20 | 1.0000 |
| ppo_forecast_safe vs rule_based_shield | reward | -3.061 | 20/20 | 0.0000 |
| rule_based_noshield vs rule_based_shield | cost_usd | -18.544 | 20/20 | 0.0000 |
| rule_based_noshield vs rule_based_shield | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| rule_based_noshield vs rule_based_shield | deferred_remaining_kwh | +0.000 | 0/20 | 1.0000 |
| rule_based_noshield vs rule_based_shield | peak_import_kw | +0.000 | 0/20 | 1.0000 |
| rule_based_noshield vs rule_based_shield | battery_degradation_usd | +22.064 | 0/20 | 0.0001 |
| rule_based_noshield vs rule_based_shield | violation_rate | +0.383 | 0/20 | 0.0001 |
| rule_based_noshield vs rule_based_shield | reward | +0.372 | 0/20 | 0.0000 |

## 5. Ablation (same metrics)
| ablation | comparison | metric | mean diff | first lower on | p |
|---|---|---|---|---|---|
| forecast (no shield) | ppo_forecast vs ppo | cost_usd | +9.033 | 0/20 | 0.0000 |
| forecast (no shield) | ppo_forecast vs ppo | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| forecast (no shield) | ppo_forecast vs ppo | peak_import_kw | -14.903 | 20/20 | 0.0000 |
| forecast (no shield) | ppo_forecast vs ppo | violation_rate | -0.033 | 20/20 | 0.0001 |
| forecast (no shield) | ppo_forecast vs ppo | reward | -0.007 | 11/20 | 0.7562 |
| forecast (shield) | ppo_forecast_safe vs ppo_safe | cost_usd | -4.927 | 20/20 | 0.0000 |
| forecast (shield) | ppo_forecast_safe vs ppo_safe | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| forecast (shield) | ppo_forecast_safe vs ppo_safe | peak_import_kw | +0.256 | 1/20 | 0.0007 |
| forecast (shield) | ppo_forecast_safe vs ppo_safe | violation_rate | +0.000 | 0/20 | 1.0000 |
| forecast (shield) | ppo_forecast_safe vs ppo_safe | reward | +0.105 | 0/20 | 0.0000 |
| shield (no forecast) | ppo_safe vs ppo | cost_usd | +55.180 | 0/20 | 0.0000 |
| shield (no forecast) | ppo_safe vs ppo | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| shield (no forecast) | ppo_safe vs ppo | peak_import_kw | -8.407 | 15/20 | 0.0023 |
| shield (no forecast) | ppo_safe vs ppo | violation_rate | -0.834 | 20/20 | 0.0001 |
| shield (no forecast) | ppo_safe vs ppo | reward | -1.033 | 20/20 | 0.0000 |
| shield (forecast) | ppo_forecast_safe vs ppo_forecast | cost_usd | +41.220 | 0/20 | 0.0000 |
| shield (forecast) | ppo_forecast_safe vs ppo_forecast | unserved_kwh | +0.000 | 0/20 | 1.0000 |
| shield (forecast) | ppo_forecast_safe vs ppo_forecast | peak_import_kw | +6.753 | 2/20 | 0.0009 |
| shield (forecast) | ppo_forecast_safe vs ppo_forecast | violation_rate | -0.802 | 20/20 | 0.0001 |
| shield (forecast) | ppo_forecast_safe vs ppo_forecast | reward | -0.921 | 20/20 | 0.0000 |

## 6. Scenario robustness (mean cost USD / unserved kWh / violation rate; n=10 weeks each)
| scenario | rule_based_shield | rule_based_noshield | ppo | ppo_forecast | ppo_safe | ppo_forecast_safe |
|---|---|---|---|---|---|---|
| battery_capacity_reduction | 2053 / 0.0 / 0.00 | 2045 / 0.0 / 0.45 | 2118 / 0.0 / 0.91 | 2140 / 0.0 / 0.90 | 2159 / 0.0 / 0.00 | 2147 / 0.0 / 0.00 |
| combined_disturbance | 5410 / 0.0 / 0.00 | 5404 / 13.5 / 0.13 | 5513 / 32.5 / 0.82 | 5542 / 20.9 / 0.78 | 5548 / 0.0 / 0.00 | 5544 / 0.0 / 0.00 |
| high_demand_week | 3680 / 0.7 / 0.00 | 3660 / 35.0 / 0.28 | 3806 / 40.8 / 0.83 | 3822 / 29.8 / 0.80 | 3852 / 2.1 / 0.00 | 3848 / 2.2 / 0.00 |
| low_renewable_week | 3858 / 0.0 / 0.00 | 3853 / 0.0 / 0.14 | 3957 / 0.0 / 0.83 | 3983 / 0.0 / 0.79 | 4001 / 0.0 / 0.00 | 3997 / 0.0 / 0.00 |
| price_spike | 2312 / 0.0 / 0.00 | 2272 / 0.0 / 0.38 | 2465 / 0.0 / 0.83 | 2479 / 0.0 / 0.80 | 2609 / 0.0 / 0.00 | 2605 / 0.0 / 0.00 |
| solar_disruption | 2596 / 0.0 / 0.00 | 2579 / 0.0 / 0.34 | 2702 / 1.1 / 0.83 | 2720 / 0.0 / 0.81 | 2752 / 0.0 / 0.00 | 2747 / 0.0 / 0.00 |
| wind_disruption | 2315 / 0.0 / 0.00 | 2298 / 0.0 / 0.33 | 2433 / 0.0 / 0.83 | 2442 / 0.0 / 0.80 | 2486 / 0.0 / 0.00 | 2482 / 0.0 / 0.00 |

## 7. Measured conclusions (generated from the numbers above)
- Lowest mean cost among controllers with zero violations: **rule_based_shield** (1720.0 USD).
- ppo vs rule_based_shield, cost: +111.1 USD, lower on 0/20 test weeks, p=0.0000 -> no statistically supported cost advantage
- ppo_forecast vs rule_based_shield, cost: +120.1 USD, lower on 0/20 test weeks, p=0.0000 -> no statistically supported cost advantage
- ppo_safe vs rule_based_shield, cost: +166.2 USD, lower on 0/20 test weeks, p=0.0000 -> no statistically supported cost advantage
- ppo_forecast_safe vs rule_based_shield, cost: +161.3 USD, lower on 0/20 test weeks, p=0.0000 -> no statistically supported cost advantage

## 8. Limitations
- Synthetic data and a simplified plant; results do not transfer to real grids without validation.
- Only 3 training seeds per variant and 20 test weeks; Wilcoxon on n=20 weeks (pooled over training seeds) is not a test across training runs.
- Reward weights and degradation assumptions are documented but unvalidated; conclusions depend on them.
- Persistence forecast is weak; XGBoost forecasting is not yet integrated.
- Scenario tests use 10 weeks and fixed disturbance timing.