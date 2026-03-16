"""
APEX Platform API — FastAPI backend
All endpoints are real, connected to the actual agent system.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import time, json, asyncio, uuid
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../../.env"))

from execution.orchestrator import Orchestrator

app = FastAPI(
    title="APEX AI Platform API",
    description="Self-optimizing multi-agent AI platform",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global orchestrator instance
orchestrator: Optional[Orchestrator] = None

@app.on_event("startup")
async def startup():
    global orchestrator
    print("[APEX API] Starting orchestrator...")
    orchestrator = Orchestrator()
    print("[APEX API] Ready.")

# ── MODELS ──
class TaskRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=10000)
    context: Optional[Dict[str, Any]] = {}
    agent: Optional[str] = None
    evaluate: bool = True

class ComplexGoalRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=5000)
    context: Optional[Dict[str, Any]] = {}

class CodeRequest(BaseModel):
    task: str
    language: str = "python"
    requirements: Optional[List[str]] = []
    execute: bool = False
    critique: bool = True

class ReviewRequest(BaseModel):
    code: str
    language: str = "python"

class ResearchRequest(BaseModel):
    topic: str
    domain: str = "general"
    depth: str = "deep"

class AutomationRequest(BaseModel):
    task: str
    type: str = "script"
    platform: str = "linux"
    language: str = "bash"
    execute: bool = False

# ── HEALTH ──
@app.get("/")
async def root():
    return {
        "platform": "APEX",
        "status":   "operational",
        "version":  "1.0.0",
        "docs":     "/docs",
    }

@app.get("/health")
async def health():
    return {
        "status":    "healthy",
        "ts":        time.time(),
        "agents":    list(orchestrator.agents.keys()) if orchestrator else [],
    }

@app.get("/status")
async def status():
    if not orchestrator:
        raise HTTPException(503, "Orchestrator not ready")
    return orchestrator.status()

# ── TASK ENDPOINTS ──
@app.post("/task")
async def run_task(req: TaskRequest):
    """Route and execute any task — agent auto-selected."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    t0 = time.time()
    try:
        result = orchestrator.run_task(
            req.task,
            context=req.context,
            evaluate=req.evaluate,
            agent_override=req.agent,
        )
        return {"success": True, "result": result,
                "wall_time_ms": round((time.time() - t0) * 1000, 1)}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/task/complex")
async def run_complex(req: ComplexGoalRequest, bg: BackgroundTasks):
    """Decompose and execute a complex multi-step goal."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    try:
        result = orchestrator.run_complex(req.goal, req.context)
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(500, str(e))

# ── AGENT ENDPOINTS ──
@app.post("/agent/code")
async def code_task(req: CodeRequest):
    """Generate production-ready code."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    agent   = orchestrator.agents["coding_agent"]
    context = {
        "language":     req.language,
        "requirements": req.requirements,
        "execute":      req.execute,
        "critique":     req.critique,
    }
    result = agent.run(req.task, context)
    return result.to_dict()

@app.post("/agent/review")
async def review_code(req: ReviewRequest):
    """Security and quality code review."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    agent  = orchestrator.agents["coding_agent"]
    result = agent.review(req.code, req.language)
    return result.to_dict()

@app.post("/agent/research")
async def research(req: ResearchRequest):
    """Deep research on any topic."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    agent   = orchestrator.agents["research_agent"]
    context = {"domain": req.domain, "depth": req.depth}
    result  = agent.run(req.topic, context)
    return result.to_dict()

@app.post("/agent/automate")
async def automate(req: AutomationRequest):
    """Build automation scripts and pipelines."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    agent   = orchestrator.agents["automation_agent"]
    context = {
        "type":     req.type,
        "platform": req.platform,
        "language": req.language,
        "execute":  req.execute,
    }
    result = agent.run(req.task, context)
    return result.to_dict()

# ── MEMORY ──
@app.get("/memory")
async def memory_stats():
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    return orchestrator.memory.stats()

@app.get("/memory/search")
async def memory_search(q: str, limit: int = 5):
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    return orchestrator.memory.ltm_search(q, limit)

# ── SELF-IMPROVEMENT ──
@app.post("/improve")
async def self_improve():
    """Trigger one self-improvement loop iteration."""
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    result = orchestrator.self_improve()
    return result

@app.get("/eval/health")
async def eval_health():
    if not orchestrator:
        raise HTTPException(503, "Not ready")
    return orchestrator.evaluator.platform_health()
