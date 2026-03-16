"""
APEX Research Agent — deep research, synthesis, and fact extraction
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import time, json
from typing import Dict, List
from agents.base_agent import BaseAgent, AgentResult


class ResearchAgent(BaseAgent):
    NAME        = "research_agent"
    DESCRIPTION = "Deep research, literature synthesis, fact extraction, technical analysis"
    SYSTEM_PROMPT = """You are APEX Research Agent — a domain expert researcher.
Your job is to provide deep, accurate, well-structured research outputs.

Rules:
1. Always cite sources when known (format: [Source: name])
2. Distinguish clearly between established facts and your analysis
3. Identify contradictions and knowledge gaps explicitly
4. Use structured output: sections with headers
5. Never hallucinate statistics — flag uncertainty with "approximately" or "estimated"
6. Cross-reference claims across multiple angles"""

    def run(self, task: str, context: Dict = None) -> AgentResult:
        t0  = time.time()
        ctx = context or {}

        try:
            depth   = ctx.get("depth", "deep")   # quick / deep / exhaustive
            domain  = ctx.get("domain", "general")
            format_ = ctx.get("format", "structured")

            prompt = self._build_research_prompt(task, depth, domain, format_)
            output = self._reason_with_critique(prompt, temperature=0.4)

            # Store findings in memory
            self.memory.ltm_set(
                f"research:{task[:50]}",
                {"summary": output[:1000], "full": output},
                tags=["research", domain]
            )

            return self._make_result(True, output, task, t0,
                                     {"depth": depth, "domain": domain})
        except Exception as e:
            return self._make_result(False, str(e), task, t0)

    def _build_research_prompt(self, topic: str, depth: str,
                                domain: str, format_: str) -> str:
        depth_instructions = {
            "quick":      "Provide a concise 200-word overview with key facts.",
            "deep":       "Provide comprehensive research with multiple angles, examples, and implications.",
            "exhaustive": "Provide exhaustive research: history, current state, technical details, comparisons, open problems, and future directions.",
        }
        return f"""Research topic: {topic}
Domain: {domain}
Depth: {depth_instructions.get(depth, depth_instructions['deep'])}
Format: {format_}

Structure your response with:
## Overview
## Key Findings
## Technical Details (if applicable)
## Implications / Applications
## Open Questions / Limitations
## Summary"""

    def synthesize(self, documents: List[str], question: str) -> AgentResult:
        """Synthesize multiple documents to answer a question."""
        t0 = time.time()
        docs_text = "\n\n---\n\n".join(
            f"[Document {i+1}]\n{doc[:2000]}" for i, doc in enumerate(documents)
        )
        prompt = f"""Synthesize the following documents to answer this question:

QUESTION: {question}

DOCUMENTS:
{docs_text}

Provide:
1. Direct answer to the question
2. Evidence from the documents (cite which doc)
3. Contradictions between documents (if any)
4. Your confidence level and reasoning"""

        try:
            output = self._reason_with_critique(prompt, temperature=0.3)
            return self._make_result(True, output, f"synthesize:{question[:50]}", t0,
                                     {"doc_count": len(documents)})
        except Exception as e:
            return self._make_result(False, str(e), "synthesize", t0)

    def extract_facts(self, text: str) -> AgentResult:
        """Extract structured facts from unstructured text."""
        t0     = time.time()
        prompt = f"""Extract all factual claims from this text and structure them.

TEXT:
{text[:3000]}

Return a JSON array of facts:
[
  {{
    "fact": "...",
    "confidence": "high|medium|low",
    "category": "...",
    "source_quote": "..."
  }}
]"""
        try:
            output = self._reason(prompt, fast=True, temperature=0.1)
            try:
                facts = json.loads(output)
                return self._make_result(True, facts, "extract_facts", t0,
                                         {"fact_count": len(facts)})
            except json.JSONDecodeError:
                return self._make_result(True, output, "extract_facts", t0,
                                         {"parsed": False})
        except Exception as e:
            return self._make_result(False, str(e), "extract_facts", t0)
