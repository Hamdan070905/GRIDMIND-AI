# GRIDMIND AI: VIVA VOCE DEFENSE PREPARATION GUIDE
## 35 Technical Examination Questions & Verified Answers

**Project:** GridMind AI — Autonomous Reinforcement Learning & ML Forecasting Microgrid System  
**Prepared For:** Project Defense, Viva Voce, and Technical Audit  

---

### CATEGORY 1: REINFORCEMENT LEARNING & MDP FORMULATION

#### Q1: What is the Markov Decision Process (MDP) formulation for GridMind AI?
**Answer:** The microgrid energy management problem is formulated as a 5-tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:
- **State Space $\mathcal{S} \in \mathbb{R}^{14}$:** Battery SOC, battery temperature, building demand, solar PV generation, wind generation, electricity tariff, diurnal sine/cosine encodings, next-hour demand and renewable forecasts, previous actions, grid import availability, and deferred demand backlog.
- **Action Space $\mathcal{A} \in [-1, 1]^2$:** Continuous 2D vector for battery power fraction and flexible load curtailment fraction.
- **Transition Dynamics $\mathcal{P}$:** Physics-based battery state equations, heat exchange, and atmospheric stochastic AR(1) time series.
- **Reward Function $\mathcal{R}$:** Negative weighted sum of electricity import cost, battery degradation, peak demand penalties, unserved energy penalties, and terminal SOC adjustments.
- **Discount Factor $\gamma$:** $0.99$.

#### Q2: Why choose Proximal Policy Optimization (PPO) over DQN or DDPG/SAC?
**Answer:**
1. Our action space is **continuous 2D** ($[a_{\text{batt}}, a_{\text{flex}}] \in [-1, 1]^2$), ruling out standard Deep Q-Networks (DQN) without discretization.
2. PPO utilizes a clipped surrogate objective that limits policy updates ($\epsilon = 0.2$), preventing catastrophic policy collapse common in unconstrained policy gradient methods.
3. While off-policy algorithms like SAC or TD3 are sample efficient, on-policy PPO demonstrates superior numerical stability in complex cyber-physical environments with non-stationary renewable dynamics.

#### Q3: What is the network architecture and training hyperparameters used for PPO?
**Answer:**
- **Architecture:** Actor-Critic Multi-Layer Perceptron (MLP) with shared feature extractor $[64, 64]$ hidden units and Tanh activations.
- **Hyperparameters:** Learning rate $\alpha = 3 \times 10^{-4}$, rollout buffer size $n_{\text{steps}} = 512$, batch size $= 256$, entropy coefficient $c_2 = 0.005$, discount factor $\gamma = 0.99$, and GAE parameter $\lambda = 0.95$.
- **Environment Vectorization:** 4 parallel vectorized environments (`DummyVecEnv`), training for $1,001,472$ timesteps per model.

#### Q4: Why is `VecNormalize` necessary, and why must it be frozen during evaluation?
**Answer:** `VecNormalize` computes running empirical mean and variance to normalize heterogeneous observation inputs (e.g. demand ~300 kW, SOC ~0.5, price ~\$0.20) to zero mean and unit variance. Normalization accelerates gradient convergence. It **must be frozen (`training=False`) during validation and testing** to ensure the policy is evaluated against fixed reference statistics without test-data leakage.

#### Q5: How do you detect and prevent "Policy Collapse" during training?
**Answer:** We implemented a dedicated diagnostic callback (`PolicyCollapseDiagnosticsCallback`) that monitors:
1. Inactive battery rate ($|a_{\text{batt}}| < 0.05$). If inactive $>95\%$, the policy has collapsed to inaction.
2. Saturated battery rate ($|a_{\text{batt}}| > 0.95$).
3. Battery action standard deviation ($\sigma < 0.01$ indicates zero variance).
All 12 production Phase 5b and 3 Stage 4 models completed with zero policy collapse.

---

### CATEGORY 2: MICROGRID SIMULATION & ENERGY PHYSICS

#### Q6: How is the physical energy balance enforced at each timestep?
**Answer:** At each step $t$ ($\Delta t = 1.0\text{ h}$):
$$\text{Generation} + \text{Grid Import} + \text{Battery Discharge} = \text{Demand} + \text{Grid Export} + \text{Battery Charge} + \text{Curtailment} + \text{Unserved}$$
The balance solver strictly respects transformer limits ($500\text{ kW}$), inverter limits ($300\text{ kW}$), and battery charge/discharge bounds.

#### Q7: How is battery degradation modeled and monetized?
**Answer:** We use an affine degradation model calibrated against industrial Rainflow cycle counting for Lithium-Ion cells:
$$\text{Cost}_{\text{deg}} = C_{\text{wear\_rate}} \times |P_{\text{batt}}| \times \Delta t$$
Where $C_{\text{wear\_rate}} \approx \$0.08/\text{kWh}$ cell throughput replacement basis. Over-cycling the battery to arbitrate minor price variations is heavily penalized.

#### Q8: How does the thermal model operate?
**Answer:** Battery temperature $T_{t+1}$ follows first-order heat dissipation:
$$T_{t+1} = T_t + \left( \frac{I^2 R}{C_{\text{th}}} - \frac{T_t - T_{\text{ambient}}}{R_{\text{th}} C_{\text{th}}} \right) \Delta t$$
If temperature approaches $45^\circ\text{C}$, the safety shield forces battery power reduction. If it exceeds $50^\circ\text{C}$, a thermal trip isolates the battery.

#### Q9: Why is negative operating cost possible in the simulator?
**Answer:** When renewable generation (solar + wind) substantially exceeds commercial load, surplus energy is exported to the grid at dynamic feed-in tariffs. If export revenues exceed import costs, battery wear, and terminal SOC adjustments, net operating cost is negative (the microgrid generates net profit).

#### Q10: What is the "Terminal SOC Adjustment"?
**Answer:** If an agent leaves the battery depleted at $t=168$ ($\text{SOC} < 0.50$), it artificially deflates import cost during the week by consuming stored energy. The terminal adjustment:
$$\text{Cost}_{\text{adj}} = -(\text{SOC}_{\text{final}} - \text{SOC}_{\text{init}}) \times E_{\text{cap}} \times \bar{P}_{\text{price}} \times \eta_{\text{dis}}$$
financially debits or credits the episode to ensure fair comparisons.

---

### CATEGORY 3: SAFETY SHIELD ARCHITECTURE

#### Q11: What is the Safety Shield, and how does it guarantee $0\%$ violations?
**Answer:** The Safety Shield is an analytical projection layer between the neural policy and the physical simulator. It computes allowable power bounds $[P_{\text{min}}, P_{\text{max}}]$ that satisfy:
1. Hard SOC limits ($0.10 \le \text{SOC}_{t+1} \le 0.90$)
2. Inverter power rating ($|P_{\text{batt}}| \le 300\text{ kW}$)
3. Thermal dissipation limits ($T_{t+1} < 45^\circ\text{C}$)
4. Maximum grid import transformer headroom ($500\text{ kW}$)
If the policy proposes an unsafe action, the shield projects it to the closest boundary:
$$P_{\text{exec}} = \text{clip}(P_{\text{prop}}, P_{\text{min}}, P_{\text{max}})$$

#### Q12: Why not just use reward penalties for safety violations?
**Answer:** Neural networks optimize expected cumulative reward. Under penalty-based methods, an agent may accept occasional catastrophic safety violations (e.g. overcharging) if it yields high financial reward elsewhere. The shield provides mathematical safety guarantees.

#### Q13: Does the Safety Shield intervene often?
**Answer:** Yes. In nominal evaluation, the shield intervened in **74.07%** of steps for persistence PPO and **74.17%** for XGBoost PPO. This proves the shield is actively maintaining system safety.

---

### CATEGORY 4: XGBOOST FORECASTING SUBSYSTEM

#### Q14: What machine learning model was chosen for forecasting, and why?
**Answer:** XGBoost (Extreme Gradient Boosting) was selected for its superior tabular performance, fast inference latency ($<0.5\text{ ms}$), tree-based handling of non-linear weather interactions, and gradient-based regularization.

#### Q15: What four targets are predicted?
**Answer:** Building demand (kW), solar PV generation (kW), wind generation (kW), and TOU electricity price (\$/kWh).

#### Q16: How did you ensure zero future data leakage during feature extraction?
**Answer:** All features at step $t$ are computed using strictly past indices $\le t$. We implemented a 48-hour continuous physical burn-in before $t=0$ so lag 48 and rolling 24-hour windows are fully populated without accessing future episode steps or crossing seed boundaries.

#### Q17: What was the result of the Causality Mutation Audit?
**Answer:** In Phase 6 Stage 3, a dedicated audit script mutated all future values ($t+1 \dots 167$) by $+999.0$. All 32 test cases passed with 100% feature invariance, proving zero temporal data leakage.

---

### CATEGORY 5: EXPERIMENTAL RESULTS & STATISTICAL ANALYSIS

#### Q18: What were the 4 experimental comparison groups in Stage 4?
**Answer:**
1. **Exp A:** Phase 5b `ppo_safe` (Seeds 11, 22, 33) with Persistence forecasts.
2. **Exp B:** Phase 5b `ppo_safe` (Seeds 11, 22, 33) with XGBoost inputs (Diagnostic).
3. **Exp C:** Stage 4 `ppo_xgboost_safe` (Seeds 41, 42, 43) trained with XGBoost forecasts.
4. **Exp D:** Conventional Rule-Based controller with Safety Shield.

#### Q19: Did XGBoost forecasts improve PPO operating cost?
**Answer:** **No.** Phase 5b Persistence PPO achieved a lower mean cost (**\$1,623.74/wk**) compared to XGBoost PPO (**\$1,647.33/wk**).

#### Q20: What was the exact statistical significance of the cost difference?
**Answer:** The paired cost difference is **+\$23.59/week** (95% CI: $[+\$18.65, +\$28.52]$). Both the parametric paired t-test ($t = 9.369, p = 1.49 \times 10^{-8}$) and non-parametric Wilcoxon signed-rank test ($W = 0.0, p = 1.91 \times 10^{-6}$) confirmed that Persistence PPO is statistically significantly cheaper on 100% of test weeks (20/20 wins).

#### Q21: Why did XGBoost fail to improve economic performance?
**Answer:**
1. Persistence is a strong baseline in diurnal microgrid time series.
2. A 1-step lookahead horizon ($t+1$) is insufficient for multi-hour energy arbitrage.
3. Added forecast variance introduced covariate noise into the policy's observation space.

#### Q22: How did the RL controllers perform against the Rule-Based baseline?
**Answer:** Both PPO controllers substantially outperformed the Rule-Based controller:
- Persistence PPO saved **\$96.21/week** (5.59% cost reduction).
- XGBoost PPO saved **\$72.62/week** (4.22% cost reduction).

#### Q23: What happened in Experiment B (Diagnostic out-of-distribution evaluation)?
**Answer:** When the persistence-trained policy was given XGBoost inputs without retraining, operating cost degraded drastically to **\$1,879.78/wk** (+\$256.04 penalty), demonstrating that policies are sensitive to the specific input distribution.

---

### CATEGORY 6: STRESS TESTS & ROBUSTNESS

#### Q24: What are the 7 disturbance scenarios evaluated?
**Answer:** `high_demand_week`, `low_renewable_week`, `solar_disruption`, `wind_disruption`, `price_spike`, `battery_capacity_reduction`, and `combined_disturbance`.

#### Q25: Why did unserved energy occur in `high_demand_week`?
**Answer:** Building load exceeded the maximum transformer import limit ($500\text{ kW}$) plus maximum battery inverter power ($300\text{ kW}$). Unserved energy was caused by physical capacity exhaustion, not controller defect.

#### Q26: In which stress scenario did XGBoost PPO outperform Persistence PPO?
**Answer:** Under `battery_capacity_reduction` (-30% battery size), XGBoost PPO achieved **\$1,866.16/wk** vs. **\$1,968.19/wk** for Persistence PPO (a \$102.03 saving), showing better adaptability when battery buffer capacity is restricted.

---

### CATEGORY 7: SOFTWARE ENGINEERING & FORENSICS

#### Q27: What was the "Double-Reset Defect" discovered during evaluation auditing?
**Answer:** In `rollout_vec_norm()`, calling `raw_env.reset(seed)` followed by `venv.reset()` caused `SeedCycleWrapper` to consume two seed positions per episode because SB3 `DummyVecEnv` auto-resets on termination. This caused seeds $100–109$ to repeat as $110–119$.

#### Q28: How was the Double-Reset Defect resolved?
**Answer:** We added `set_next_seed(seed)` to `SeedCycleWrapper` and updated `rollout_vec_norm()` to set the seed on the wrapper before calling a single vector reset.

#### Q29: What was the "EvalCallback Resumption Defect"?
**Answer:** In SB3, `EvalCallback` initializes `best_mean_reward = -inf`. Resuming an interrupted training run caused the first subsequent evaluation to overwrite `best_model.zip` even with a mediocre score. We patched `stage4_experiment.py` to restore the historical best score from `evaluations.npz`.

#### Q30: How many automated tests exist in the backend test suite?
**Answer:** **71 automated unit and integration tests** across `test_core.py`, `test_forecast.py`, `test_forecast_integration.py`, `test_phase5.py`, `test_phase5b.py`, and `test_stage4.py`. All 71 tests pass.

#### Q31: How is data persistence handled between sessions?
**Answer:** Interactive user sessions and real-time step telemetry are stored in a local SQLite database (`gridmind.db`) with tables for `sessions` and `telemetry_steps`.

#### Q32: What frontend technology stack is used?
**Answer:** React 18, Vite, Tailwind CSS, Lucide icons, and Recharts for live time-series telemetry visualization.

#### Q33: How does the system communicate between backend and frontend?
**Answer:** FastAPI ASGI REST server with endpoints: `/api/reset`, `/api/step`, `/api/status`, `/api/scenarios`, and `/api/history`.

#### Q34: What are the primary future enhancements for GridMind AI?
**Answer:** Multi-step forecasting (24-hour horizon), transformer-based forecasting (PatchTST), Model Predictive Control (MPC) hybrid integration, and multi-agent microgrid clustering.

#### Q35: What is the core academic takeaway of GridMind AI?
**Answer:** Provably safe autonomous microgrid control can be achieved via RL coupled with analytical safety shields, but integrating machine learning forecasts requires multi-hour lookaheads to provide practical economic benefit over strong persistence baselines.
