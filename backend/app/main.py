"""FastAPI app. Phase 1-3: health, simulation lifecycle (rule-based control), scenarios."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rl.env import GridMindEnv
from rl.baseline import RuleBasedController
from sim.grid import SCENARIOS

app = FastAPI(title="GridMind AI", version="0.3.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
state = dict(env=None, status="idle", last=None, controller=RuleBasedController())

class StartReq(BaseModel):
    seed: int = 0; use_safety: bool = True

def _need_env():
    if state["env"] is None: raise HTTPException(409, {"error": "no_simulation", "message": "Start a simulation first"})
    return state["env"]

@app.get("/api/health")
def health(): return {"status": "ok", "version": app.version}

@app.post("/api/simulation/start")
def start(r: StartReq):
    env = GridMindEnv(use_forecast=False, use_safety=r.use_safety, seed=r.seed); env.reset(); state.update(env=env, status="running", last=None)
    return {"status": "running", "steps_total": env.cfg.steps}

@app.post("/api/simulation/step")
def step():
    env = _need_env()
    if state["status"] != "running": raise HTTPException(409, {"error": "not_running", "status": state["status"]})
    _, _, _, trunc, info = env.step(state["controller"].act(env)); state["last"] = info["telemetry"]
    if trunc: state["status"] = "finished"
    return {"status": state["status"], "telemetry": state["last"]}

@app.post("/api/simulation/pause")
def pause(): _need_env(); state["status"] = "paused"; return {"status": "paused"}
@app.post("/api/simulation/resume")
def resume(): _need_env(); state["status"] = "running"; return {"status": "running"}
@app.post("/api/simulation/stop")
def stop(): _need_env(); state["status"] = "stopped"; return {"status": "stopped"}
@app.post("/api/simulation/reset")
def reset(): state.update(env=None, status="idle", last=None); return {"status": "idle"}
@app.get("/api/simulation/status")
def status():
    env = state["env"]; return {"status": state["status"], "t": env.t if env else 0, "last": state["last"], "summary": env.summary() if env else None}

@app.get("/api/scenarios")
def scenarios(): return {"scenarios": list(SCENARIOS)}
class ScenReq(BaseModel):
    name: str; duration_steps: int = 12
@app.post("/api/scenarios/apply")
def apply(r: ScenReq):
    env = _need_env()
    if r.name not in SCENARIOS: raise HTTPException(422, {"error": "unknown_scenario", "valid": list(SCENARIOS)})
    env.apply_scenario(r.name, r.duration_steps); return {"applied": r.name, "until_step": env.scenario_until}
