# RUN THIS BEFORE extracting the patch zip. From D:\GRIDMIND-AI
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
New-Item -ItemType Directory -Force backup_phase5_$ts\backend, outputs\phase5_original, outputs\phase5_corrected | Out-Null
Copy-Item backend\sim, backend\rl, backend\tests, backend\app, backend\requirements.txt -Destination backup_phase5_$ts\backend -Recurse
Copy-Item outputs\evaluation_*.csv, outputs\PHASE5_research_comparison.md -Destination outputs\phase5_original -ErrorAction SilentlyContinue
Write-Host "Backup: backup_phase5_$ts ; originals copied to outputs\phase5_original (models\ is untouched; new models go to models\phase5_corrected)"
