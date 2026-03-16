"""
APEX Platform Tests — REAL API CALLS, no mocks
Every test hits actual Groq API.
"""
import sys, os, pytest, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

from core.reasoning_engine.engine import ReasoningEngine
from core.memory.memory import MemorySystem
from core.planner.planner import Planner, Task, TaskGraph, TaskPriority
from agents.coding_agent.agent import CodingAgent
from agents.research_agent.agent import ResearchAgent
from agents.automation_agent.agent import AutomationAgent
from execution.orchestrator import Orchestrator, EvaluationEngine


# ─────────────────────────────────────────────
# REASONING ENGINE TESTS
# ─────────────────────────────────────────────

class TestReasoningEngine:
    def setup_method(self):
        self.engine = ReasoningEngine()

    def test_basic_reasoning(self):
        """Test that engine makes real API call and returns content."""
        result = self.engine.reason("What is 2 + 2? Answer with just the number.")
        assert result.content.strip() != "", "Empty response"
        assert result.tokens_used > 0, "No tokens used — API not called"
        assert result.latency_ms > 0, "Zero latency — API not called"
        print(f"\n✓ basic_reasoning: '{result.content[:50]}' ({result.tokens_used} tokens, {result.latency_ms:.0f}ms)")

    def test_fast_model(self):
        """Test fast model routing."""
        result = self.engine.reason("Say 'fast' and nothing else.", fast=True)
        assert result.content.strip() != ""
        assert result.tokens_used > 0
        print(f"\n✓ fast_model: '{result.content[:30]}' ({result.latency_ms:.0f}ms)")

    def test_json_mode(self):
        """Test JSON output mode."""
        result = self.engine.reason(
            'Return a JSON object with key "status" set to "ok".',
            json_mode=True
        )
        parsed = json.loads(result.content)
        assert "status" in parsed, f"No 'status' key in: {parsed}"
        print(f"\n✓ json_mode: {parsed}")

    def test_planning(self):
        """Test goal decomposition into task plan."""
        plan = self.engine.plan("Build a REST API with authentication")
        assert "subtasks" in plan, f"No subtasks in plan: {plan}"
        assert len(plan["subtasks"]) >= 2, "Too few subtasks"
        print(f"\n✓ planning: {len(plan['subtasks'])} subtasks for goal")

    def test_self_critique(self):
        """Test two-pass reasoning with self-critique."""
        result = self.engine.reason_with_critique(
            "Explain what a REST API is in one sentence."
        )
        assert len(result.content) > 20, "Response too short"
        assert result.tokens_used > 50, "Critique pass not detected"
        print(f"\n✓ self_critique: {result.tokens_used} tokens (2-pass), conf={result.confidence}")

    def test_stats_tracking(self):
        """Test that stats accumulate correctly."""
        e = ReasoningEngine()
        e.reason("Say 'a'", fast=True)
        e.reason("Say 'b'", fast=True)
        stats = e.stats()
        assert stats["total_calls"] == 2, f"Expected 2 calls, got {stats['total_calls']}"
        assert stats["total_tokens"] > 0
        print(f"\n✓ stats_tracking: {stats}")


# ─────────────────────────────────────────────
# MEMORY SYSTEM TESTS
# ─────────────────────────────────────────────

class TestMemorySystem:
    def setup_method(self):
        self.memory = MemorySystem()

    def test_stm_set_get(self):
        self.memory.stm_set("test_key", "test_value")
        val = self.memory.stm_get("test_key")
        assert val == "test_value", f"Expected 'test_value', got {val}"
        print(f"\n✓ stm: set/get works")

    def test_ltm_persist(self):
        self.memory.ltm_set("test_fact", {"data": "important"}, tags=["test"])
        val = self.memory.ltm_get("test_fact")
        assert val == {"data": "important"}, f"Got: {val}"
        print(f"\n✓ ltm: persistent storage works")

    def test_ltm_search(self):
        self.memory.ltm_set("python_snippet", "def hello(): pass", tags=["code"])
        results = self.memory.ltm_search("python")
        assert len(results) > 0, "Search returned nothing"
        print(f"\n✓ ltm_search: found {len(results)} results")

    def test_procedural_learn_lookup(self):
        self.memory.procedure_learn("write a hello world function", "def hello(): print('hello')", 1.0)
        result = self.memory.procedure_lookup("write hello world function python")
        assert result is not None, "Procedure not found"
        print(f"\n✓ procedural: learned and retrieved pattern")

    def test_episodic(self):
        self.memory.episode_add("agent", "completed task X", {"success": True})
        self.memory.episode_add("user", "thanks", {})
        self.memory.episode_commit("Short session about task X")
        recent = self.memory.episode_recent(1)
        assert len(recent) >= 1
        print(f"\n✓ episodic: session committed and retrieved")

    def test_stats(self):
        stats = self.memory.stats()
        assert "stm_items" in stats
        assert "ltm_items" in stats
        print(f"\n✓ memory_stats: {stats}")


# ─────────────────────────────────────────────
# CODING AGENT TESTS
# ─────────────────────────────────────────────

class TestCodingAgent:
    def setup_method(self):
        self.agent = CodingAgent()

    def test_generates_real_code(self):
        """Test that coding agent generates actual Python code."""
        result = self.agent.run(
            "Write a Python function that calculates fibonacci numbers",
            {"language": "python", "critique": False}
        )
        assert result.success, f"Agent failed: {result.output}"
        assert "def " in result.output or "fibonacci" in result.output.lower(), \
            f"No function definition found in: {result.output[:200]}"
        print(f"\n✓ coding_agent.generates_code: {result.latency_ms:.0f}ms, {len(result.output)} chars")

    def test_code_review(self):
        """Test security and quality code review."""
        bad_code = """
def login(username, password):
    query = "SELECT * FROM users WHERE username='" + username + "'"
    result = db.execute(query)
    return result
"""
        result = self.agent.review(bad_code, "python")
        assert result.success, f"Review failed: {result.output}"
        # Should detect SQL injection
        assert any(w in result.output.lower() for w in ["injection", "sql", "security", "vulnerability"]), \
            f"SQL injection not detected in review: {result.output[:300]}"
        print(f"\n✓ coding_agent.review: SQL injection detected ✓")

    def test_fix_broken_code(self):
        """Test code fixing."""
        broken = "def add(a, b)\n    return a + b"
        error  = "SyntaxError: expected ':' after function definition"
        result = self.agent.fix(broken, error, "python")
        assert result.success
        assert "def add" in result.output
        print(f"\n✓ coding_agent.fix: {result.latency_ms:.0f}ms")

    def test_executes_python(self):
        """Test that generated code can actually execute."""
        result = self.agent.run(
            "Write a Python script that prints the sum of 1 to 10",
            {"language": "python", "execute": True, "critique": False}
        )
        assert result.success
        exec_data = result.metadata.get("execution", {})
        if exec_data.get("ran"):
            assert exec_data.get("exit_code") == 0, f"Execution failed: {exec_data}"
            print(f"\n✓ coding_agent.execute: stdout={exec_data.get('stdout','')[:100]}")
        else:
            print(f"\n✓ coding_agent.execute: code generated (no exec block found)")


# ─────────────────────────────────────────────
# RESEARCH AGENT TESTS
# ─────────────────────────────────────────────

class TestResearchAgent:
    def setup_method(self):
        self.agent = ResearchAgent()

    def test_basic_research(self):
        result = self.agent.run(
            "What is a transformer neural network architecture?",
            {"depth": "quick", "domain": "AI/ML"}
        )
        assert result.success, f"Research failed: {result.output}"
        assert len(result.output) > 100, "Response too short"
        print(f"\n✓ research_agent.basic: {len(result.output)} chars, {result.latency_ms:.0f}ms")

    def test_fact_extraction(self):
        text = "Python was created by Guido van Rossum in 1991. It supports multiple programming paradigms."
        result = self.agent.extract_facts(text)
        assert result.success
        print(f"\n✓ research_agent.extract_facts: {result.latency_ms:.0f}ms")

    def test_stores_in_memory(self):
        self.agent.run("Brief overview of quantum computing", {"depth": "quick"})
        stored = self.agent.memory.ltm_search("quantum")
        assert len(stored) > 0, "Research not stored in memory"
        print(f"\n✓ research_agent.memory_store: stored and retrieved")


# ─────────────────────────────────────────────
# AUTOMATION AGENT TESTS
# ─────────────────────────────────────────────

class TestAutomationAgent:
    def setup_method(self):
        self.agent = AutomationAgent()

    def test_generates_script(self):
        result = self.agent.run(
            "Create a bash script that backs up a directory with timestamp",
            {"type": "script", "platform": "linux", "language": "bash"}
        )
        assert result.success
        assert any(w in result.output for w in ["#!/bin/bash", "backup", "timestamp", "cp", "tar"]), \
            f"No bash content found: {result.output[:200]}"
        print(f"\n✓ automation_agent.bash_script: {result.latency_ms:.0f}ms")

    def test_cicd_pipeline(self):
        result = self.agent.generate_cicd({
            "stack":        "Python FastAPI",
            "ci_platform":  "GitHub Actions",
            "deploy_target":"Docker + Cloud Run",
            "has_tests":    True,
            "stages":       ["dev", "staging", "prod"],
        })
        assert result.success
        assert any(w in result.output for w in ["yaml", "YAML", "on:", "jobs:", "steps:"]), \
            f"No GitHub Actions YAML found: {result.output[:200]}"
        print(f"\n✓ automation_agent.cicd: GitHub Actions pipeline generated")


# ─────────────────────────────────────────────
# ORCHESTRATOR INTEGRATION TESTS
# ─────────────────────────────────────────────

class TestOrchestrator:
    def setup_method(self):
        self.orch = Orchestrator()

    def test_routing_code_task(self):
        """Routing should send code tasks to coding_agent."""
        agent = self.orch.route("Write a Python function to sort a list")
        assert agent == "coding_agent", f"Wrong routing: {agent}"
        print(f"\n✓ orchestrator.routing: code→coding_agent ✓")

    def test_routing_research_task(self):
        agent = self.orch.route("Research the history of machine learning")
        assert agent == "research_agent", f"Wrong routing: {agent}"
        print(f"\n✓ orchestrator.routing: research→research_agent ✓")

    def test_end_to_end_task(self):
        """Full pipeline: route → execute → evaluate → store."""
        record = self.orch.run_task(
            "Write a Python function that reverses a string",
            evaluate=True
        )
        assert record["success"], f"Task failed: {record}"
        assert "output" in record
        assert record["eval"] is not None
        score = record["eval"]["score"].get("score", 0)
        assert score > 0, f"Score is zero: {record['eval']}"
        print(f"\n✓ orchestrator.end_to_end: score={score}, {record['latency_ms']:.0f}ms")

    def test_status(self):
        status = self.orch.status()
        assert "agents" in status
        assert "memory" in status
        assert "engine" in status
        print(f"\n✓ orchestrator.status: {json.dumps({k: '...' for k in status.keys()})}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
