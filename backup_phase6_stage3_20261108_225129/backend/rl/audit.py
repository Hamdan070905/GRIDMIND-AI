"""Phase 5 audit: validates evaluation CSVs and writes outputs/PHASE5_research_comparison.md (all numbers computed from the CSVs).
Run from backend/:  python -m rl.audit"""
import pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[2]; O = ROOT/"outputs"
M = ["cost_usd","unserved_kwh","curtailed_kwh","renewable_utilization","peak_import_kw","battery_degradation_usd","reward","violation_rate","intervention_rate"]
raw = pd.read_csv(O/"evaluation_raw.csv"); L = []; P = L.append
P("# Phase 5 – Evaluation audit and comparison (auto-generated from CSVs)\n\n## 1. Integrity checks")
P(f"- rows: {len(raw)}; controllers: {sorted(raw.controller.unique())}; seeds: {sorted(raw.seed.unique())}")
n = raw.groupby("controller").size(); P(f"- rows per controller: {n.to_dict()} -> {'OK' if n.nunique()==1 else 'PROBLEM: unequal'}")
P(f"- missing columns: {[m for m in M if m not in raw] or 'none'}; NaN/inf cells: {int(raw[[m for m in M if m in raw]].replace([np.inf,-np.inf],np.nan).isna().sum().sum())}")
P(f"- duplicate (controller,seed): {int(raw.duplicated(['controller','seed']).sum())}")
for m,lo,hi in [("renewable_utilization",0,1),("violation_rate",0,1),("intervention_rate",0,1)]:
    P(f"- {m} in [{lo},{hi}]: {bool(raw[m].between(lo,hi).all())}")
P(f"- non-negative cost terms: {bool((raw[['unserved_kwh','curtailed_kwh','peak_import_kw','battery_degradation_usd']]>=0).all().all())}")
try:
    s = pd.read_csv(O/"evaluation_summary.csv", header=[0,1], index_col=0); g = raw.drop(columns="seed").groupby("controller").agg(["mean","std"])
    d = float(np.nanmax(np.abs(s.values.astype(float)-g[s.columns].values.astype(float)))); P(f"- summary CSV vs recomputed raw: max abs diff {d:.3g} -> {'OK' if d<1e-6 else 'MISMATCH'}")
except Exception as e: P(f"- summary CSV check failed: {e}")
P("\n## 2. Mean ± std over seeds (n per controller above)")
P("| controller | "+" | ".join(M)+" |\n|"+"---|"*(len(M)+1))
for c,gdf in raw.groupby("controller"): P(f"| {c} | "+" | ".join(f"{gdf[m].mean():.3f} ± {gdf[m].std():.3f}" for m in M)+" |")
P("\n## 3. Paired comparison vs rule_based (same seeds); negative diff = lower than rule_based")
try:
    from scipy.stats import wilcoxon
except Exception: wilcoxon = None
rb = raw[raw.controller=="rule_based"].set_index("seed")
P("| controller | metric | mean diff | wins/seeds | Wilcoxon p |\n|---|---|---|---|---|")
for c in [x for x in raw.controller.unique() if x!="rule_based"]:
    o = raw[raw.controller==c].set_index("seed").loc[rb.index]
    for m in ["cost_usd","unserved_kwh","renewable_utilization","peak_import_kw","battery_degradation_usd","reward"]:
        diff = o[m]-rb[m]; better = (diff>0) if m in("renewable_utilization","reward") else (diff<0)
        p = "n/a"
        if wilcoxon and (diff!=0).any():
            try: p = f"{wilcoxon(diff).pvalue:.4f}"
            except Exception: pass
        P(f"| {c} | {m} | {diff.mean():+.3f} | {int(better.sum())}/{len(diff)} | {p} |")
P("\n## 4. Automatic flags")
for c,gdf in raw.groupby("controller"):
    if gdf.violation_rate.max()==0: P(f"- {c}: violation_rate is 0 on every seed (structural if safety layer is on; not evidence of learning)")
    if gdf.unserved_kwh.mean()>0: P(f"- {c}: mean unserved energy {gdf.unserved_kwh.mean():.2f} kWh (cost_usd EXCLUDES the unserved penalty)")
    if gdf.cost_usd.std()/abs(gdf.cost_usd.mean())>0.15: P(f"- {c}: cost CV>15% across seeds -> wide spread")
P("- Only 1 training seed per variant: std above is across evaluation weeks, NOT across training runs.")
(O/"PHASE5_research_comparison.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
