import asyncio, json, os, threading, numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from stable_baselines3 import PPO
from .env import GridMindEnv, rule_policy
from . import train as T
app = FastAPI(title="GridMind AI", version="0.1")
S = dict(env=None, obs=None, policy=None, state="stopped", name="rule", log=[], train=dict(running=False))
def _policy(name):
    if name == "rule": return rule_policy, False, False
    if not os.path.exists(f"models/{name}.zip"): raise HTTPException(404, "model not found")
    m = PPO.load(f"models/{name}"); return (lambda o: m.predict(o, deterministic=True)[0]), name != "ppo_nofc", name == "ppo_fc_safe"
@app.get("/api/health")
def health(): return dict(status="ok")
@app.post("/api/simulation/start")
def start(controller: str = "rule", scenario: str | None = None, seed: int = 1):
    pol, uf, sf = _policy(controller)
    e = GridMindEnv(uf, sf, fixed_seed=seed, scenario=scenario); S.update(env=e, obs=e.reset()[0], policy=pol, state="running", name=controller, log=[])
    return dict(state="running")
@app.post("/api/simulation/{cmd}")
def ctl(cmd: str):
    if cmd not in ("pause", "resume", "stop", "reset") or S["env"] is None: raise HTTPException(400, "invalid command")
    if cmd == "reset": S["obs"] = S["env"].reset(seed=S["env"].fixed_seed)[0]; S["log"] = []; S["state"] = "paused"
    else: S["state"] = dict(pause="paused", resume="running", stop="stopped")[cmd]
    return dict(state=S["state"])
def tick():
    e = S["env"]; a = S["policy"](S["obs"]); o, r, te, tr, info = e.step(a); S["obs"] = o
    rec = dict(v=1, t=e.t, controller=S["name"], reward=r, **{k: (float(v) if not isinstance(v, list) else v) for k, v in info.items()})
    S["log"].append(rec)
    if te or tr: S["state"] = "stopped"
    return rec
@app.get("/api/simulation/status")
def status(): return dict(state=S["state"], controller=S["name"], steps=len(S["log"]), summary=S["env"].summary() if S["env"] and S["log"] else None)
@app.websocket("/ws/telemetry")
async def ws(w: WebSocket):
    await w.accept()
    try:
        while True:
            if S["state"] == "running": await w.send_json(tick())
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, RuntimeError): pass
@app.post("/api/training/start")
def tstart(name: str = "ppo_fc_safe", use_forecast: bool = True, safety: bool = True, timesteps: int = 20000, lr: float = 3e-4):
    if S["train"]["running"]: raise HTTPException(409, "training already running")
    S["train"] = dict(running=True, name=name, error=None)
    def job():
        try: T.train(name, use_forecast, safety, timesteps, lr=lr)
        except Exception as ex: S["train"]["error"] = str(ex)
        finally: S["train"]["running"] = False
    threading.Thread(target=job, daemon=True).start(); return dict(started=name)
@app.get("/api/training/status")
def tstatus():
    p = f"results/train_{S['train'].get('name','')}.json"
    return {**S["train"], "progress": json.load(open(p)) if os.path.exists(p) else None}
@app.get("/api/models")
def models(): return [f[:-4] for f in os.listdir("models") if f.endswith(".zip")]
@app.get("/api/comparison")
def comparison():
    if not os.path.exists("results/eval_summary.csv"): raise HTTPException(404, "run evaluate first")
    import pandas as pd; return json.loads(pd.read_csv("results/eval_raw.csv").groupby(["scenario", "method"]).mean(numeric_only=True).reset_index().to_json(orient="records"))
