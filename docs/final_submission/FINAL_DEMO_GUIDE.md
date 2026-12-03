# GRIDMIND AI: FINAL DEMONSTRATION & PRESENTATION GUIDE
## Step-by-Step Operator Runbook for Live Academic & Technical Demos

**Project Root:** `D:\GRIDMIND-AI`  
**Target Audience:** Evaluators, Professors, Technical Auditors, and System Operators  

---

## 1. PREREQUISITES & ENVIRONMENT SETUP

1. Open PowerShell or Command Prompt in VS Code:
   ```powershell
   cd D:\GRIDMIND-AI
   ```
2. Activate the Python virtual environment:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
3. Verify test suite health:
   ```powershell
   pytest backend/tests -v
   ```
   *(Expected output: 71 passed)*

---

## 2. STARTING THE APPLICATION STACK

### Step 1: Launch Backend API Server
In Terminal 1:
```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
- Server API URL: `http://127.0.0.1:8000`
- Interactive Swagger Documentation: `http://127.0.0.1:8000/docs`

### Step 2: Launch Frontend Web Dashboard
In Terminal 2:
```powershell
cd D:\GRIDMIND-AI\frontend
npm run dev
```
- Web Application URL: `http://localhost:5173`

---

## 3. LIVE DEMONSTRATION SEQUENCE

### Demo 1: Autonomous PPO Energy Management (Live Dispatch)
1. Navigate to `http://localhost:5173` in your browser.
2. Select **Controller:** `PPO Autonomous (Safe)`.
3. Select **Forecast Mode:** `Persistence` (or `XGBoost ML`).
4. Enter **Episode Seed:** `100` (Week 1 of evaluation test set).
5. Click **Initialize / Reset Episode**.
   - Observe initial Battery SOC at 50% ($250\text{ kWh}$), Temperature at $20^\circ\text{C}$.
6. Click **Auto Step** (or step manually).
   - Watch the policy charge the battery during midday solar surplus ($P_{\text{solar}} > 200\text{ kW}$) and discharge during the peak tariff window ($17:00–21:00$, price $\$0.30/\text{kWh}$).
   - Notice the live accumulation of operating costs and export revenues.

### Demo 2: Safety Shield Intervention Under Aggressive Disturbance
1. In the Dashboard, open the **Scenario Injection** dropdown.
2. Select **Scenario:** `Solar Disruption` (simulates sudden cloud cover / PV trip at step 72).
3. Continue stepping through steps $72–120$.
4. Observe the **Safety Shield Telemetry Card**:
   - When the agent attempts to discharge the battery past the $10\%$ lower bound, the shield intervenes:
     - `Reasons: ['soc_min_bound']`
     - Proposed power $P_{\text{prop}} = -150\text{ kW} \implies$ Executed power $P_{\text{exec}} = 0\text{ kW}$.
   - Safety violations counter remains strictly **0**.

### Demo 3: Machine Learning Forecasting Comparison
1. Reset the simulator with **Forecast Mode:** `XGBoost`.
2. Inspect the live observation telemetry:
   - `predicted_demand_kw` (Index 8) updates with ML predictions.
   - `predicted_renewable_kw` (Index 9) reflects combined solar and wind ML forecasts.
3. Contrast with the raw generation curves to demonstrate causal feature tracking.

### Demo 4: Database Session History
1. Complete a 168-hour episode.
2. Navigate to the **Historical Sessions** tab in the UI.
3. Review the persisted session summary:
   - Total Cost ($)
   - Final SOC
   - Total Shield Interventions
   - Direct verification that all step data was persisted to SQLite (`gridmind.db`).

---

## 4. TROUBLESHOOTING & COMMON ISSUES

| Symptom | Cause | Solution |
| :--- | :--- | :--- |
| `FastAPI: ModuleNotFoundError: No module named 'sim'` | Python path missing backend | Ensure `--app-dir backend` is included in the uvicorn command. |
| Port 8000 already in use | Stale python process running | Run `Get-Process python \| Stop-Process` in PowerShell. |
| Frontend displays "Backend Offline" | FastAPI server not started | Confirm terminal 1 shows `Uvicorn running on http://127.0.0.1:8000`. |
| Browser shows stale evaluation metrics | Browser cached assets | Hard refresh the browser (`Ctrl + F5`). |
