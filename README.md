# GridMind AI (Phases 1-4 delivered)
Smart-grid digital twin + PPO energy management. See docs/PHASE_COMPLETION.md for exact verified status.

## Run (Windows PowerShell, from D:\GRIDMIND-AI)
1. `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`
2. Tests:      `cd backend; ..\.venv\Scripts\python -m pytest -q tests`   (expect 20 passed; PPO smoke test needs torch+SB3)
3. Backend:    `scripts\run_backend.ps1`  -> http://localhost:8000/docs
4. Frontend:   `scripts\run_frontend.ps1` -> http://localhost:5173
5. Train PPO (from backend\): `python -m rl.train --variant ppo_forecast_safe --timesteps 200000 --seed 0`
   Variants: `ppo`, `ppo_forecast`, `ppo_forecast_safe`. Models saved to `models\<run_id>\`.
6. Evaluate on unseen seeds: `python -m rl.evaluate --models ppo=..\models\<run1> ppo_forecast=..\models\<run2> ppo_forecast_safe=..\models\<run3>`
   -> `outputs\evaluation_raw.csv`, `outputs\evaluation_summary.csv` (mean/std). Only these files are real results.

Sign convention: battery action +1 = charge, -1 = discharge. Data are SYNTHETIC. Forecast in Phases 3-5 is a same-hour-yesterday persistence baseline; XGBoost arrives in Phase 6.
