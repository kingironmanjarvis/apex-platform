"""
APEX Reasoning Engine — Real LLM calls via Groq API
No mocks. Every call hits the real API.
"""
import os, json, time, asyncio
from typing import Optional, List, Dict, Any
from groq import Groq
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../../.env"))

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL        = os.environ.get("MODEL",      "llama3-70b-8192")
FAST_MODEL   = os.environ.get("FAST_MODEL", "llama3-8b-8192")
MAX_TOKENS   = int(os.environ.get("MAX_TOKENS", 8192))


class ReasoningResult:
    def __init__(self, content: str, model: str, tokens_used: int,
                 latency_ms: float, confidence: float = 1.0):
        self.content      = content
        self.model        = model
        self.tokens_used  = tokens_used
        self.latency_ms   = latency_ms
        self.confidence   = confidence

    def to_dict(self) -> Dict:
        return {
            "content":     self.content,
            "model":       self.model,
            "tokens_used": self.tokens_used,
            "latency_ms":  round(self.latency_ms, 1),
            "confidence":  self.confidence,
        }

    def __repr__(self):
        return (f"ReasoningResult(tokens={self.tokens_used}, "
                f"latency={self.latency_ms:.0f}ms, conf={self.confidence:.2f})")


class ReasoningEngine:
    """
    Multi-pass reasoning engine with self-critique and confidence scoring.
    Uses Groq for fast inference.
    """

    SYSTEM_PROMPT = """You are APEX — an autonomous AI engineering system.
You reason step-by-step, produce complete working solutions, and never use placeholders.
When asked to build something: design it, implement it, test it mentally, then deliver it.
Be precise, honest about uncertainty, and always prefer working solutions over elegant descriptions."""

    def __init__(self):
        self.call_count   = 0
        self.total_tokens = 0
        self.error_count  = 0

    def reason(
        self,
        prompt: str,
        system: Optional[str] = None,
        fast: bool = False,
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> ReasoningResult:
        """Single reasoning pass — real Groq API call."""
        model = FAST_MODEL if fast else MODEL
        sys   = system or self.SYSTEM_PROMPT
        t0    = time.time()

        kwargs = dict(
            model=model,
            messages=[
                {"role": "system",  "content": sys},
                {"role": "user",    "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens or MAX_TOKENS,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = client.chat.completions.create(**kwargs)
            latency  = (time.time() - t0) * 1000
            content  = resp.choices[0].message.content
            tokens   = resp.usage.total_tokens
            self.call_count   += 1
            self.total_tokens += tokens
            return ReasoningResult(content, model, tokens, latency)
        except Exception as e:
            self.error_count += 1
            raise RuntimeError(f"ReasoningEngine.reason failed: {e}")

    def reason_with_critique(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
    ) -> ReasoningResult:
        """
        Two-pass: generate answer, then self-critique and improve.
        Falls back to single pass if second call fails.
        """
        # Pass 1: Generate
        result1 = self.reason(prompt, system=system, temperature=temperature)

        # Pass 2: Critique
        critique_prompt = f"""You previously answered this question:

QUESTION: {prompt}

YOUR ANSWER:
{result1.content}

Now critically review your answer:
1. Is it complete and correct?
2. Are there any errors, gaps, or improvements needed?
3. Provide an improved final answer (or confirm it's correct as-is).

Output ONLY the final improved answer — no meta-commentary."""

        try:
            result2 = self.reason(critique_prompt, system=system,
                                  temperature=max(0.1, temperature - 0.1))
            combined_latency = result1.latency_ms + result2.latency_ms
            combined_tokens  = result1.tokens_used + result2.tokens_used
            return ReasoningResult(
                result2.content, result2.model,
                combined_tokens, combined_latency,
                confidence=0.95,
            )
        except Exception:
            return result1  # graceful fallback

    def plan(self, goal: str) -> Dict[str, Any]:
        """Break a goal into structured subtasks. Returns JSON."""
        prompt = f"""Break this goal into a structured execution plan:

GOAL: {goal}

Return a JSON object with this exact structure:
{{
  "goal": "...",
  "complexity": "low|medium|high",
  "estimated_steps": <number>,
  "subtasks": [
    {{
      "id": 1,
      "title": "...",
      "description": "...",
      "agent": "coding_agent|research_agent|automation_agent|planner",
      "depends_on": [],
      "estimated_ms": <number>
    }}
  ],
  "risks": ["..."],
  "success_criteria": ["..."]
}}"""
        result = self.reason(prompt, json_mode=True, temperature=0.2)
        try:
            return json.loads(result.content)
        except json.JSONDecodeError:
            return {"goal": goal, "error": "plan parse failed", "raw": result.content}

    def score_output(self, task: str, output: str) -> Dict[str, Any]:
        """Objectively score an agent's output. Returns JSON."""
        prompt = f"""Evaluate this AI agent output objectively.

TASK: {task}

OUTPUT:
{output}

Return a JSON object:
{{
  "score": <0.0-1.0>,
  "completeness": <0.0-1.0>,
  "correctness": <0.0-1.0>,
  "quality": <0.0-1.0>,
  "issues": ["..."],
  "improvements": ["..."],
  "verdict": "pass|fail|partial"
}}"""
        result = self.reason(prompt, json_mode=True, fast=True, temperature=0.1)
        try:
            return json.loads(result.content)
        except json.JSONDecodeError:
            return {"score": 0.5, "verdict": "partial", "error": "parse failed"}

    def stats(self) -> Dict:
        return {
            "total_calls":  self.call_count,
            "total_tokens": self.total_tokens,
            "error_count":  self.error_count,
            "avg_tokens":   self.total_tokens // max(1, self.call_count),
        }


# Module-level singleton
engine = ReasoningEngine()
