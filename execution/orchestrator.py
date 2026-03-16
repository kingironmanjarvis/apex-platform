"""
APEX Meta-Controller / Orchestrator
Manages agent lifecycle, task routing, evaluation, and self-improvement loop.
"""
import sys, os, time, json, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import Dict, List, Optional, Any
from core.reasoning_engine.engine import ReasoningEngine, engine as default_engine
from core.memory.memory import MemorySystem, memory as default_memory
from core.planner.planner import Planner, TaskGraph, TaskStatus
from agents.coding_agent.agent import CodingAgent
from agents.research_agent.agent import ResearchAgent
from agents.automation_agent.agent import AutomationAgent
from agents.base_agent import AgentResult


class EvaluationEngine:
    """Scores agent outputs and tracks performance over time."""

    def __init__(self, reasoning_engine: ReasoningEngine):
        self.engine  = reasoning_engine
        self.history: List[Dict] = []

    def evaluate(self, task: str, result: AgentResult) -> Dict:
        if not result.success:
            score = {"score": 0.0, "verdict": "fail",
                     "completeness": 0.0, "correctness": 0.0,
                     "quality": 0.0, "issues": [result.output],
                     "improvements": ["Fix the error first"]}
        else:
            score = self.engine.score_output(task, str(result.output)[:2000])

        record = {
            "eval_id":    str(uuid.uuid4())[:8],
            "agent_id":   result.agent_id,
            "task":       task[:200],
            "score":      score,
            "latency_ms": result.latency_ms,
            "ts":         time.time(),
        }
        self.history.append(record)
        return record

    def agent_performance(self, agent_id: str) -> Dict:
        records = [r for r in self.history if r["agent_id"] == agent_id]
        if not records:
            return {"agent_id": agent_id, "evaluations": 0}
        scores = [r["score"].get("score", 0.5) for r in records]
        return {
            "agent_id":    agent_id,
            "evaluations": len(records),
            "avg_score":   sum(scores) / len(scores),
            "min_score":   min(scores),
            "max_score":   max(scores),
            "pass_rate":   sum(1 for s in scores if s >= 0.7) / len(scores),
        }

    def platform_health(self) -> Dict:
        if not self.history:
            return {"status": "no_data"}
        recent = self.history[-50:]
        scores = [r["score"].get("score", 0.5) for r in recent]
        return {
            "total_evaluations": len(self.history),
            "recent_avg_score":  round(sum(scores) / len(scores), 3),
            "pass_rate":         round(sum(1 for s in scores if s >= 0.7) / len(scores), 3),
            "status":            "healthy" if sum(scores)/len(scores) > 0.7 else "degraded",
        }


class ImprovementEngine:
    """Analyzes weaknesses and proposes/applies improvements."""

    def __init__(self, reasoning_engine: ReasoningEngine,
                 memory: MemorySystem, eval_engine: EvaluationEngine):
        self.engine    = reasoning_engine
        self.memory    = memory
        self.evaluator = eval_engine
        self.improvement_log: List[Dict] = []

    def analyze(self) -> Dict:
        """Analyze current platform state and identify improvement targets."""
        health   = self.evaluator.platform_health()
        history  = self.evaluator.history[-30:]

        if not history:
            return {"improvements": [], "reason": "insufficient_data"}

        # Find weakest areas
        weak_tasks = [
            r for r in history
            if r["score"].get("score", 1.0) < 0.7
        ]

        analysis_prompt = f"""Analyze this AI platform performance data and identify specific improvements.

Platform Health: {json.dumps(health, indent=2)}

Recent weak results ({len(weak_tasks)} failures/low-scores):
{json.dumps([{"task": r["task"], "score": r["score"].get("score"), "issues": r["score"].get("issues", [])} for r in weak_tasks[:10]], indent=2)}

Identify:
1. Root causes of failures
2. Specific architectural improvements
3. Prompt improvements
4. Priority order for fixes

Return as JSON:
{{
  "root_causes": ["..."],
  "improvements": [
    {{
      "target": "agent_name|system|prompt",
      "change": "...",
      "expected_impact": "...",
      "priority": "high|medium|low"
    }}
  ],
  "immediate_actions": ["..."]
}}"""

        result = self.engine.reason(analysis_prompt, json_mode=True, temperature=0.2)
        try:
            analysis = json.loads(result.content)
        except Exception:
            analysis = {"error": "parse_failed", "raw": result.content[:500]}

        record = {"ts": time.time(), "health": health, "analysis": analysis}
        self.improvement_log.append(record)
        self.memory.ltm_set("last_improvement_analysis", record, tags=["improvement"])
        return analysis

    def apply_prompt_improvement(self, agent_name: str,
                                  new_system_prompt: str) -> bool:
        """Update an agent's system prompt based on improvement analysis."""
        self.memory.ltm_set(
            f"improved_prompt:{agent_name}",
            new_system_prompt,
            tags=["improvement", "prompt", agent_name]
        )
        return True


class Orchestrator:
    """
    Meta-Controller — routes tasks, manages agents, runs improvement loop.
    This is the top-level system brain.
    """

    def __init__(self):
        self.engine    = default_engine
        self.memory    = default_memory
        self.planner   = Planner(self.engine)
        self.evaluator = EvaluationEngine(self.engine)
        self.improver  = ImprovementEngine(self.engine, self.memory, self.evaluator)

        # Agent registry
        self.agents = {
            "coding_agent":     CodingAgent(self.engine, self.memory),
            "research_agent":   ResearchAgent(self.engine, self.memory),
            "automation_agent": AutomationAgent(self.engine, self.memory),
        }

        self.task_history: List[Dict] = []
        self.loop_count = 0
        print(f"[APEX] Orchestrator initialized. Agents: {list(self.agents.keys())}")

    def route(self, task: str, context: Dict = None) -> str:
        """Use LLM to route a task to the right agent."""
        prompt = f"""Given this task, choose the best agent to handle it.

Task: {task}

Available agents:
- coding_agent: writes code, reviews code, fixes bugs, builds software
- research_agent: research questions, technical analysis, fact-finding, synthesis  
- automation_agent: CI/CD pipelines, scripts, workflows, system automation

Return ONLY the agent name (e.g. "coding_agent"), nothing else."""

        result = self.engine.reason(prompt, fast=True, temperature=0.0)
        agent_name = result.content.strip().lower().replace('"', '').replace("'", "")

        # Validate
        if agent_name not in self.agents:
            # Fallback: keyword matching
            task_lower = task.lower()
            if any(w in task_lower for w in ["code", "build", "write", "function", "class", "debug", "fix"]):
                return "coding_agent"
            elif any(w in task_lower for w in ["research", "explain", "what is", "how does", "analyze", "compare"]):
                return "research_agent"
            else:
                return "automation_agent"
        return agent_name

    def run_task(self, task: str, context: Dict = None,
                 evaluate: bool = True, agent_override: str = None) -> Dict:
        """
        Execute a single task end-to-end:
        Route → Execute → Evaluate → Store
        """
        t0         = time.time()
        agent_name = agent_override or self.route(task, context)
        agent      = self.agents[agent_name]

        print(f"[APEX] → Routing to {agent_name}: '{task[:60]}...'")

        result   = agent.run(task, context or {})
        eval_rec = None

        if evaluate:
            eval_rec = self.evaluator.evaluate(task, result)
            print(f"[APEX] ← Score: {eval_rec['score'].get('score', '?')} "
                  f"| Verdict: {eval_rec['score'].get('verdict', '?')} "
                  f"| {result.latency_ms:.0f}ms")

        record = {
            "run_id":     str(uuid.uuid4())[:8],
            "task":       task,
            "agent":      agent_name,
            "success":    result.success,
            "output":     result.output,
            "eval":       eval_rec,
            "latency_ms": result.latency_ms,
            "ts":         time.time(),
        }
        self.task_history.append(record)
        self.memory.episode_add("orchestrator", f"Ran: {task[:100]}", {"agent": agent_name})
        return record

    def run_complex(self, goal: str, context: Dict = None) -> Dict:
        """
        Decompose and execute a complex multi-step goal.
        Uses planner to build task graph, then executes in dependency order.
        """
        print(f"\n[APEX] Complex goal: '{goal[:80]}'")
        print("[APEX] Decomposing into task graph...")

        graph    = self.planner.decompose(goal)
        results  = []
        max_iter = 50
        iters    = 0

        while not graph.is_complete() and iters < max_iter:
            ready = graph.get_ready()
            if not ready:
                break

            for task_obj in ready:
                graph.mark_running(task_obj.id)
                print(f"  [Task {task_obj.id}] {task_obj.title[:60]}...")

                ctx = {**(context or {}), "task_id": task_obj.id,
                       "task_meta": task_obj.metadata}
                record = self.run_task(
                    task_obj.description or task_obj.title,
                    ctx,
                    agent_override=task_obj.agent
                         if task_obj.agent in self.agents else None
                )

                if record["success"]:
                    graph.mark_done(task_obj.id, record["output"])
                    results.append(record)
                else:
                    # Retry once
                    if task_obj.retries < task_obj.max_retries:
                        task_obj.retries += 1
                        task_obj.status = TaskStatus.PENDING
                        print(f"  [Task {task_obj.id}] Retrying ({task_obj.retries}/{task_obj.max_retries})...")
                    else:
                        graph.mark_failed(task_obj.id, record.get("output", "Unknown error"))
                        results.append(record)
            iters += 1

        summary = graph.summary()
        print(f"\n[APEX] Completed: {summary['done']}/{summary['total']} tasks "
              f"| {summary['failed']} failed")

        return {
            "goal":     goal,
            "summary":  summary,
            "tasks":    graph.to_list(),
            "results":  results,
            "success":  summary["failed"] == 0,
        }

    def self_improve(self) -> Dict:
        """Run one iteration of the self-improvement loop."""
        self.loop_count += 1
        print(f"\n[APEX] Self-improvement loop #{self.loop_count}")

        analysis = self.improver.analyze()
        improvements = analysis.get("improvements", [])
        applied = 0

        for imp in improvements:
            if imp.get("priority") == "high" and imp.get("target") in self.agents:
                print(f"  Applying: {imp.get('change', '')[:80]}...")
                # In production this would modify agent prompts / configs
                self.memory.ltm_set(
                    f"improvement_{self.loop_count}_{imp['target']}",
                    imp, tags=["improvement", "applied"]
                )
                applied += 1

        return {
            "loop":       self.loop_count,
            "analysis":   analysis,
            "applied":    applied,
            "health":     self.evaluator.platform_health(),
        }

    def status(self) -> Dict:
        return {
            "platform":     "APEX",
            "version":      os.environ.get("PLATFORM_VERSION", "1.0.0"),
            "agents":       {name: a.stats() for name, a in self.agents.items()},
            "memory":       self.memory.stats(),
            "engine":       self.engine.stats(),
            "evaluator":    self.evaluator.platform_health(),
            "loop_count":   self.loop_count,
            "tasks_run":    len(self.task_history),
        }
