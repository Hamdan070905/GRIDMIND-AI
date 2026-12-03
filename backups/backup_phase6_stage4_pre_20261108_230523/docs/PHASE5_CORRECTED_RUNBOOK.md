# Phase 5 corrected - runbook (PowerShell, D:\GRIDMIND-AI, venv active)
1. `powershell -ExecutionPolicy Bypass -File scripts\phase5_backup.ps1`  (BEFORE extracting the patch)
2. Extract GRIDMIND-AI_phase5_corrected_patch.zip into D:\GRIDMIND-AI (it adds/overwrites only backend\sim, backend\rl, backend\tests\test_phase5.py, scripts, docs)
3. `pip install tabulate scipy`
4. `cd backend; python -m pytest -q tests`   <- if your old PPO smoke test calls the old train() return value, update it (train() now returns a dict; see tests\test_phase5.py)
5. `python -m rl.experiment smoke`           <- 4 short runs (4096 steps each); note wall_seconds, then check models\phase5_smoke
6. `python -m rl.experiment train`           <- 12 runs x 200k steps, resumable (skips finished runs). Benchmark CPU vs `--device cuda` using smoke first.
7. `python -m rl.experiment evaluate`        <- outputs\phase5_corrected\{evaluation_raw,evaluation_summary,training_runs,scenario_robustness}.csv
8. `python -m rl.experiment report`          <- PHASE5_CORRECTED_RESEARCH_REPORT.md
Send me the report (or CSVs) for review. Do not start Phase 6 until approved.
