"""
APEX Automation Agent — generates automation scripts, workflows, and pipelines
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import time, subprocess, tempfile, json
from typing import Dict
from agents.base_agent import BaseAgent, AgentResult


class AutomationAgent(BaseAgent):
    NAME        = "automation_agent"
    DESCRIPTION = "Builds automation scripts, CI/CD pipelines, workflows, and system tasks"
    SYSTEM_PROMPT = """You are APEX Automation Agent — a DevOps and automation expert.
You build real, executable automation solutions.

Rules:
1. Generate complete, immediately runnable scripts
2. Include error handling and logging in every script
3. For shell scripts: set -e, set -u, trap for cleanup
4. For CI/CD: include all steps from lint to deploy
5. Prefer idempotent operations
6. Add health checks and rollback mechanisms
7. Document every non-obvious step with inline comments"""

    def run(self, task: str, context: Dict = None) -> AgentResult:
        t0  = time.time()
        ctx = context or {}
        try:
            task_type = ctx.get("type", "script")
            platform  = ctx.get("platform", "linux")
            lang      = ctx.get("language", "bash")

            prompt = self._build_prompt(task, task_type, platform, lang, ctx)
            output = self._reason_with_critique(prompt, temperature=0.2)

            # Try safe execution if requested
            exec_result = None
            if ctx.get("execute", False) and lang in ("python", "bash"):
                exec_result = self._safe_execute(output, lang)

            return self._make_result(True, output, task, t0,
                                     {"type": task_type, "platform": platform,
                                      "execution": exec_result})
        except Exception as e:
            return self._make_result(False, str(e), task, t0)

    def _build_prompt(self, task: str, task_type: str, platform: str,
                      lang: str, ctx: Dict) -> str:
        parts = [
            f"Build a {task_type} automation for: {task}",
            f"Platform: {platform}",
            f"Language: {lang}",
        ]
        if ctx.get("services"):
            parts.append(f"Services involved: {', '.join(ctx['services'])}")
        if ctx.get("trigger"):
            parts.append(f"Trigger: {ctx['trigger']}")
        if ctx.get("schedule"):
            parts.append(f"Schedule: {ctx['schedule']}")
        parts.append("\nProvide the complete, production-ready automation.")
        return "\n".join(parts)

    def _safe_execute(self, code_output: str, lang: str) -> Dict:
        """Execute in a controlled environment with strict limits."""
        import re
        blocks = re.findall(r"```(?:" + lang + r")?\n(.*?)```", code_output, re.DOTALL)
        if not blocks:
            return {"ran": False, "reason": "no_code_block"}

        code = blocks[0]
        suffix = ".py" if lang == "python" else ".sh"
        with tempfile.NamedTemporaryFile(suffix=suffix, mode="w", delete=False) as f:
            f.write(code)
            fname = f.name

        try:
            cmd = ["python3", fname] if lang == "python" else ["bash", fname]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            return {
                "ran":       True,
                "exit_code": result.returncode,
                "stdout":    result.stdout[:500],
                "stderr":    result.stderr[:300],
                "success":   result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {"ran": True, "success": False, "reason": "timeout_15s"}
        except Exception as e:
            return {"ran": False, "reason": str(e)}
        finally:
            try:
                os.unlink(fname)
            except Exception:
                pass

    def generate_cicd(self, repo_info: Dict) -> AgentResult:
        """Generate a complete CI/CD pipeline."""
        t0 = time.time()
        prompt = f"""Generate a complete CI/CD pipeline for:
- Stack: {repo_info.get('stack', 'Python')}
- Platform: {repo_info.get('ci_platform', 'GitHub Actions')}
- Deploy target: {repo_info.get('deploy_target', 'Docker + Cloud Run')}
- Has tests: {repo_info.get('has_tests', True)}
- Environment stages: {repo_info.get('stages', ['dev', 'staging', 'prod'])}

Include:
1. Complete YAML configuration file
2. Lint → Test → Build → Deploy stages
3. Environment-specific configs
4. Secrets management
5. Rollback strategy
6. Notification on failure"""

        try:
            output = self._reason_with_critique(prompt, temperature=0.2)
            return self._make_result(True, output, "generate_cicd", t0,
                                     {"platform": repo_info.get("ci_platform")})
        except Exception as e:
            return self._make_result(False, str(e), "generate_cicd", t0)
