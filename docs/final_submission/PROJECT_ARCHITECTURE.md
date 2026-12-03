# GRIDMIND AI: SYSTEM ARCHITECTURE & TECHNICAL SPECIFICATIONS
## Comprehensive Engineering & Dataflow Architecture

**Project Root:** `D:\GRIDMIND-AI`  
**Classification:** Autonomous Microgrid Cyber-Physical Control Architecture  
**Release:** Final Submission Version (November 2026)  

---

## 1. END-TO-END SYSTEM TOPOLOGY

```mermaid
flowchart TB
    subgraph UI ["Presentation Layer (Frontend)"]
        WEB["React + Vite Single-Page Application"]
        DASH["Real-Time Dispatch Dashboard"]
        CHART["Recharts Live Telemetry Stream"]
        HIST["Historical Session & Scenario Viewer"]
        WEB --- DASH
        WEB --- CHART
        WEB --- HIST
    end

    subgraph API ["Application & Serving Layer (Backend)"]
        FAST["FastAPI ASGI Server (backend/app/main.py)"]
        ROUTER["REST API Endpoints (/api/step, /api/reset, /api/status)"]
        SESS["Session State Manager & Telemetry Serializer"]
        FAST --- ROUTER
        ROUTER --- SESS
    end

    subgraph RL ["Autonomous Control Layer (Reinforcement Learning)"]
        PPO["PPO Neural Policy (Actor-Critic MLP 64x64)"]
        NORM["VecNormalize Observation Normalization Wrapper"]
        SHIELD["Analytical Safety Shield Layer (sim/safety.py)"]
        ENV["GridMindEnv Microgrid Simulator (backend/rl/env.py)"]
        NORM --> PPO
        PPO -->|"Proposed Action [b_prop, f_prop]"| SHIELD
        SHIELD -->|"Enforced Action [b_exec, f_exec]"| ENV
        ENV -->|"Next Obs (14-dim)"| NORM
    end

    subgraph ML ["Machine Learning Forecasting Subsystem"]
        BURN["48-Hour Causal Burn-In Buffer"]
        FEAT["Causal Feature Extractor (backend/forecast/dataset.py)"]
        MODELS["XGBoost Multi-Target Regressors (Demand, Solar, Wind, Price)"]
        PRED["Batch Predictor / Bound Enforcer (backend/forecast/models.py)"]
        BURN --> FEAT
        FEAT --> MODELS
        MODELS --> PRED
        PRED -->|"Next-Hour Forecasts"| ENV
    end

    subgraph DB ["Persistence & Storage Layer"]
        SQL["SQLite Database (gridmind.db)"]
        CHECK["Model Checkpoints (models/phase5b/, models/phase6_stage4/)"]
        CSV["Evaluation Datasets (outputs/phase5b/, outputs/phase6_stage4/)"]
    end

    WEB <-->|"HTTP JSON / REST"| FAST
    SESS <-->|"Action / Step"| ENV
    SESS -->|"Persist Run Telemetry"| SQL
```

---

## 2. BACKEND & FRONTEND INTERACTION FLOW

### REST API Lifecycle
1. **`POST /api/reset`**:
   - Client sends requested episode seed and configuration parameters (`forecast_mode`, `use_safety`, `controller_type`).
   - Backend initializes a new `GridMindEnv` instance, precomputes forecasts if in `xgboost` mode, and resets the battery state ($\text{SOC} = 0.50$, $T = 25^\circ\text{C}$).
   - Returns initial 14-dimensional observation and step 0 telemetry.
2. **`POST /api/step`**:
   - Client requests a single step (or allows policy auto-stepping).
   - If autonomous PPO mode is selected, observation vector is normalized via `VecNormalize` and fed to `model.predict(obs, deterministic=True)`.
   - The proposed action $[a^{\text{batt}}_{\text{prop}}, a^{\text{flex}}_{\text{prop}}]$ passes through the Safety Shield, which projects it to $[a^{\text{batt}}_{\text{exec}}, a^{\text{flex}}_{\text{exec}}]$.
   - Environment steps physical simulation ($\Delta t = 1.0\text{ h}$), calculates energy balance, degradation cost, grid imports/exports, and reward terms.
   - Response payload returns:
     ```json
     {
       "step": 12,
       "telemetry": {
         "solar_kw": 210.4,
         "wind_kw": 45.2,
         "demand_kw": 185.0,
         "price": 0.18,
         "soc": 0.584,
         "batt_temp": 28.3,
         "executed_kw": 70.6,
         "import_kw": 0.0,
         "export_kw": 0.0,
         "reasons": [],
         "predicted_demand_kw": 192.1,
         "predicted_renewable_kw": 248.5
       },
       "reward": -18.42,
       "done": false
     }
     ```

---

## 3. RL TRAINING & EVALUATION PIPELINE

```mermaid
sequenceDiagram
    autonumber
    participant TrainScript as Training Pipeline (rl/train.py)
    participant VecEnv as DummyVecEnv + VecNormalize
    participant PPO as Stable-Baselines3 PPO
    participant EvalCB as EvalCallback + VecNormalizeBest
    participant Disk as Checkpoint Store

    TrainScript->>VecEnv: make_train_env(seed=41, n_envs=4, norm_obs=True)
    TrainScript->>PPO: Initialize MlpPolicy(net_arch=[64, 64], lr=3e-4)
    loop Every 512 steps x 4 envs (Batch = 2048)
        PPO->>VecEnv: Step batch & collect rollouts
        PPO->>PPO: Optimize Actor & Critic networks (PPO loss)
    end
    loop Every 20,000 steps
        PPO->>EvalCB: Evaluate on fixed validation seeds (5000-5004)
        opt If new best validation reward
            EvalCB->>Disk: Save best_model.zip & vec_normalize_best.pkl
        end
    end
    loop Every 100,000 steps
        PPO->>Disk: Save periodic ckpt_X_steps.zip & vec_normalize_X_steps.pkl
    end
    PPO->>Disk: Save final_model.zip & vec_normalize.pkl
```

---

## 4. CAUSAL FORECASTING SUBSYSTEM DATAFLOW

### Feature Engineering Architecture
To strictly prevent future information leakage into forecasting models:
1. **48-Hour Continuous Burn-in:** Episode time $t \in [0, 167]$ is preceded by 48 steps of continuous physical burn-in ($t \in [-48, -1]$) using a deterministic derived seed $(s \times 100\,003 + 777) \pmod{2^{31} - 1}$.
2. **Causal Indexing:** For predicting target $Y_{t+1}$ at time $t$:
   - Calendar features: $\text{hod}(t)$, $\text{dow}(t)$, $\sin(2\pi \cdot \text{hod}/24)$, $\cos(2\pi \cdot \text{hod}/24)$, $\text{is\_weekend}$.
   - Exogenous features: Ambient temperature $T_{\text{amb}}(t)$, clear-sky irradiance $I_{\text{clear}}(t)$, ambient lags ($t-1, t-24$).
   - Autoregressive lags: $Y(t), Y(t-1), Y(t-2), Y(t-3), Y(t-23), Y(t-24), Y(t-25), Y(t-47), Y(t-48)$.
   - Rolling past statistics: Mean, standard deviation, minimum, and maximum strictly over past windows $[t - W + 1 : t + 1]$ for $W \in \{6, 12, 24\}$.
3. **Physical Domain Clipping:**
   - $\text{Demand} \in [0, 600]\text{ kW}$
   - $\text{Solar} \in [0, 300]\text{ kW}$
   - $\text{Wind} \in [0, 250]\text{ kW}$
   - $\text{Price} \in [0.01, 1.00]\text{ \$/kWh}$

---

## 5. DATABASE SCHEMA (`gridmind.db`)

The SQLite persistence layer tracks interactive simulation runs:
- **`sessions` Table:**
  - `session_id` (TEXT, Primary Key)
  - `start_time` (DATETIME)
  - `controller_type` (TEXT)
  - `forecast_mode` (TEXT)
  - `seed` (INTEGER)
  - `total_cost_usd` (REAL)
  - `renewable_utilization` (REAL)
  - `violation_count` (INTEGER)
- **`telemetry_steps` Table:**
  - `session_id` (TEXT, Foreign Key)
  - `timestep` (INTEGER)
  - `demand_kw`, `solar_kw`, `wind_kw`, `price_usd`
  - `battery_soc`, `battery_temp_c`
  - `battery_kw_executed`, `flex_kw_executed`
  - `grid_import_kw`, `grid_export_kw`
  - `shield_intervened` (BOOLEAN)
  - `intervention_reasons` (TEXT)
