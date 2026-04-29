import json
import os
import re
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from base import BaseAgent


class QueryPlannerAgent(BaseAgent):
    """
    Planner agent that turns free-form user intent into a factor taxonomy.
    Falls back to deterministic heuristics if LLM output is invalid.
    """

    _STOPWORDS = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "for",
        "with",
        "that",
        "this",
        "into",
        "from",
        "then",
        "than",
        "about",
        "should",
        "would",
        "could",
        "make",
        "build",
        "create",
        "generate",
        "workflow",
        "agent",
        "agentic",
        "data",
        "json",
    }

    _SYNONYM_EXPANSIONS = {
        "jira": ["ticket", "issue", "story", "task"],
        "trace": ["log", "event_flow", "execution_path"],
        "bug": ["defect", "failure", "incident"],
        "error": ["timeout", "invalid_input", "dependency_failure"],
        "priority": ["low", "medium", "high"],
        "mobile": ["android", "ios", "web_mobile"],
        "api": ["rest", "graphql", "service_call"],
        "retry": ["single_retry", "exponential_backoff", "manual_retry"],
        "security": ["auth", "access_control", "token_validation"],
    }

    def build_prompt(self, user_query: str) -> str:
        return f"""You are a Planner Agent in a synthetic data agentic pipeline.
Given any user objective, extract meaningful factors and a taxonomy that can be sampled non-deterministically.

User objective:
{user_query}

Return ONLY valid JSON with this exact shape:
{{
  "goal_summary": "<brief summary of user objective>",
  "factors": {{
    "focus_area": ["<option1>", "<option2>"],
    "operation_mode": ["analysis", "generation", "validation", "monitoring"],
    "risk_profile": ["low_risk", "medium_risk", "high_risk", "critical_risk"],
    "execution_style": ["real_time", "batch", "event_driven"],
    "sequence_pattern": ["linear_success", "error_then_retry_then_success", "multi_step_branching"],
    "quality_gate": ["schema_consistency", "causal_order_check", "semantic_alignment"]
  }},
  "notes": ["<short implementation note>"]
}}

Rules:
- factors must be relevant to user objective
- every factor must have at least 2 options
- keep options concise, lower_snake_case where possible
"""

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", text.lower())

    def heuristic_factors(self, user_query: str) -> Dict[str, Any]:
        tokens = [t for t in self._tokenize(user_query) if t not in self._STOPWORDS]
        unique_tokens: List[str] = []
        for token in tokens:
            if token not in unique_tokens:
                unique_tokens.append(token)

        seed_terms = unique_tokens[:8] if unique_tokens else ["general", "workflow", "quality"]
        discovered_expansions: List[str] = []
        for token in seed_terms:
            discovered_expansions.extend(self._SYNONYM_EXPANSIONS.get(token, []))

        factors: Dict[str, List[str]] = {
            "focus_area": seed_terms[: min(4, len(seed_terms))],
            "operation_mode": ["analysis", "generation", "validation", "monitoring"],
            "risk_profile": ["low_risk", "medium_risk", "high_risk", "critical_risk"],
            "execution_style": ["real_time", "batch", "event_driven"],
            "sequence_pattern": [
                "linear_success",
                "error_then_retry_then_success",
                "multi_step_branching",
            ],
            "quality_gate": [
                "schema_consistency",
                "causal_order_check",
                "semantic_alignment",
            ],
        }
        if discovered_expansions:
            factors["semantic_expansion"] = list(dict.fromkeys(discovered_expansions))[:6]

        return {
            "goal_summary": f"Agentic plan for objective: {user_query[:120]}",
            "factors": factors,
            "notes": ["Generated from heuristic fallback (LLM unavailable or invalid response)."],
        }

    def plan(self, user_query: str, use_llm: bool = True) -> Dict[str, Any]:
        if not use_llm:
            return self.heuristic_factors(user_query)

        try:
            raw = self.call_llm(self.build_prompt(user_query))
            parsed = self.parse_json(raw)
            if parsed.get("_parse_error"):
                return self.heuristic_factors(user_query)
            if not isinstance(parsed.get("factors"), dict):
                return self.heuristic_factors(user_query)
            return parsed
        except Exception:
            return self.heuristic_factors(user_query)

