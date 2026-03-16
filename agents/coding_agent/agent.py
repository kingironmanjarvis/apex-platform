"""
APEX Coding Agent — generates, reviews, and fixes real code via Groq
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import re, time, subprocess, tempfile
from typing import Dict, Optional
from agents.base_agent import BaseAgent, AgentResult


class CodingAgent(BaseAgent):
    NAME        = "coding_agent"
    DESCRIPTION = "Writes production-ready code, reviews, debugs, and executes it"
    SYSTEM_PROMPT = """You are APEX Coding Agent — an elite software engineer.
Rules you NEVER break:
1. Write complete, working code — no placeholders, no TODOs, no ellipsis
2. Include proper error handling in every function
3. Add type hints to all Python functions
4. Every code block must be immediately runnable
5. When fixing bugs, explain the root cause first
6. Always write the simplest correct solution, not the cleverest

Output format for code generation:
- Start with a brief explanation (2-3 sentences)
- Then the complete code block in a ```language fence
- Then a brief test/usage example"""

    def run(self, task: str, context: Dict = None) -> AgentResult:
        t0  = time.time()
        ctx = context or {}
        try:
            # Check procedural memory for similar patterns
            cached = self.memory.procedure_lookup(task)
            if cached and ctx.get("use_cache", True):
                return self._make_result(True, cached, task, t0,
                                         {"source": "procedural_cache"})

            lang     = ctx.get("language", "python")
            critique = ctx.get("critique", True)

            prompt = self._build_prompt(task, lang, ctx)

            if critique:
                output = self._reason_with_critique(prompt, temperature=0.2)
            else:
                output = self._reason(prompt, temperature=0.2)

            # Try to execute if Python
            exec_result = None
            if lang == "python" and ctx.get("execute", False):
                exec_result = self._execute_python(output)

            # Learn the pattern
            self.memory.procedure_learn(task, output, success_rate=1.0)

            metadata = {"language": lang, "critique": critique}
            if exec_result:
                metadata["execution"] = exec_result

            return self._make_result(True, output, task, t0, metadata)

        except Exception as e:
            return self._make_result(False, str(e), task, t0,
                                     {"error_type": type(e).__name__})

    def _build_prompt(self, task: str, lang: str, ctx: Dict) -> str:
        parts = [f"Task: {task}", f"Language: {lang}"]
        if ctx.get("existing_code"):
            parts.append(f"\nExisting code to build upon or fix:\n```{lang}\n{ctx['existing_code']}\n```")
        if ctx.get("requirements"):
            parts.append(f"\nRequirements:\n" + "\n".join(f"- {r}" for r in ctx["requirements"]))
        if ctx.get("constraints"):
            parts.append(f"\nConstraints:\n" + "\n".join(f"- {c}" for c in ctx["constraints"]))
        return "\n".join(parts)

    def _execute_python(self, code_output: str) -> Dict:
        """Extract and run Python code from LLM output."""
        # Extract code blocks
        blocks = re.findall(r"```(?:python)?\n(.*?)```", code_output, re.DOTALL)
        if not blocks:
            return {"ran": False, "reason": "no_code_block_found"}

        code = blocks[0]
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(code)
            fname = f.name

        try:
            result = subprocess.run(
                ["python3", fname],
                capture_output=True, text=True, timeout=10
            )
            return {
                "ran":       True,
                "exit_code": result.returncode,
                "stdout":    result.stdout[:500],
                "stderr":    result.stderr[:300],
                "success":   result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {"ran": True, "success": False, "reason": "timeout"}
        except Exception as e:
            return {"ran": False, "reason": str(e)}
        finally:
            try:
                os.unlink(fname)
            except Exception:
                pass

    def review(self, code: str, language: str = "python") -> AgentResult:
        """Perform a security and quality code review."""
        t0     = time.time()
        prompt = f"""Perform a thorough code review of this {language} code.

```{language}
{code}
```

Review for:
1. Security vulnerabilities (injection, auth bypass, data exposure)
2. Logic errors and edge cases
3. Performance issues
4. Code quality and maintainability
5. Missing error handling

For each issue found: describe the problem, its severity (critical/high/medium/low), and the fix.
Then provide an improved version of the code with all issues fixed."""

        try:
            output = self._reason_with_critique(prompt, temperature=0.1)
            return self._make_result(True, output, f"review:{language}", t0,
                                     {"type": "review", "language": language})
        except Exception as e:
            return self._make_result(False, str(e), "review", t0)

    def fix(self, code: str, error: str, language: str = "python") -> AgentResult:
        """Fix code given an error message."""
        t0     = time.time()
        prompt = f"""Fix this {language} code that is producing an error.

BROKEN CODE:
```{language}
{code}
```

ERROR:
{error}

1. Identify the root cause of the error
2. Provide the complete fixed code
3. Explain what you changed and why"""

        try:
            output = self._reason(prompt, temperature=0.1)
            return self._make_result(True, output, f"fix:{error[:50]}", t0,
                                     {"type": "fix", "error": error[:200]})
        except Exception as e:
            return self._make_result(False, str(e), "fix", t0)
