"""
APEX Base Agent — all agents inherit from this
"""
import time, uuid
from typing import Any, Dict, Optional
from core.reasoning_engine.engine import ReasoningEngine, engine as default_engine
from core.memory.memory import MemorySystem, memory as default_memory


class AgentResult:
    def __init__(self, success: bool, output: Any, agent_id: str,
                 task: str, latency_ms: float, tokens: int = 0,
                 metadata: Dict = None):
        self.success    = success
        self.output     = output
        self.agent_id   = agent_id
        self.task       = task
        self.latency_ms = latency_ms
        self.tokens     = tokens
        self.metadata   = metadata or {}
        self.ts         = time.time()

    def to_dict(self) -> Dict:
        return {
            "success":    self.success,
            "output":     str(self.output)[:2000],
            "agent_id":   self.agent_id,
            "task":       self.task[:200],
            "latency_ms": round(self.latency_ms, 1),
            "tokens":     self.tokens,
            "metadata":   self.metadata,
        }

    def __repr__(self):
        status = "✓" if self.success else "✗"
        return f"AgentResult({status} {self.agent_id}, {self.latency_ms:.0f}ms)"


class BaseAgent:
    NAME        = "base_agent"
    DESCRIPTION = "Base agent — do not use directly"
    SYSTEM_PROMPT = "You are a helpful AI agent."

    def __init__(self, engine: ReasoningEngine = None, memory: MemorySystem = None):
        self.id      = f"{self.NAME}_{str(uuid.uuid4())[:6]}"
        self.engine  = engine or default_engine
        self.memory  = memory or default_memory
        self.run_count   = 0
        self.success_count = 0
        self.fail_count  = 0
        self.total_tokens = 0
        self.total_latency_ms = 0.0

    def run(self, task: str, context: Dict = None) -> AgentResult:
        """Override this in subclasses."""
        raise NotImplementedError

    def _reason(self, prompt: str, fast: bool = False,
                temperature: float = 0.3) -> str:
        """Convenience wrapper around engine."""
        result = self.engine.reason(
            prompt, system=self.SYSTEM_PROMPT,
            fast=fast, temperature=temperature
        )
        self.total_tokens += result.tokens_used
        return result.content

    def _reason_with_critique(self, prompt: str, temperature: float = 0.3) -> str:
        result = self.engine.reason_with_critique(
            prompt, system=self.SYSTEM_PROMPT, temperature=temperature
        )
        self.total_tokens += result.tokens_used
        return result.content

    def _make_result(self, success: bool, output: Any, task: str,
                     t0: float, metadata: Dict = None) -> AgentResult:
        latency = (time.time() - t0) * 1000
        self.run_count   += 1
        self.total_latency_ms += latency
        if success:
            self.success_count += 1
        else:
            self.fail_count += 1
        # Store in episodic memory
        self.memory.episode_add(
            role=self.NAME,
            content=str(output)[:500],
            metadata={"task": task[:200], "success": success, "latency_ms": latency}
        )
        return AgentResult(success, output, self.id, task, latency,
                           metadata=metadata)

    def stats(self) -> Dict:
        return {
            "agent_id":        self.id,
            "name":            self.NAME,
            "run_count":       self.run_count,
            "success_rate":    self.success_count / max(1, self.run_count),
            "fail_count":      self.fail_count,
            "total_tokens":    self.total_tokens,
            "avg_latency_ms":  self.total_latency_ms / max(1, self.run_count),
        }
