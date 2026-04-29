import random
import time
from typing import Any, Dict, List, Tuple

import streamlit as st

from agents.query_planner import QueryPlannerAgent


def _sample_scenario(factors: Dict[str, List[str]]) -> Dict[str, str]:
    scenario: Dict[str, str] = {}
    for key, values in factors.items():
        if not values:
            continue
        scenario[key] = random.choice(values)
    return scenario


def _build_meta_prompt(user_query: str, scenario: Dict[str, str]) -> str:
    parts = [f"{k}={v}" for k, v in scenario.items()]
    return (
        "User objective: "
        f"{user_query.strip()} | "
        "Generate one realistic synthetic instance using: "
        + ", ".join(parts)
    )


def _generate_generic_output(user_query: str, scenario: Dict[str, str]) -> Dict[str, Any]:
    title = f"Synthetic scenario for: {scenario.get('focus_area', 'general')}"
    sequence_pattern = scenario.get("sequence_pattern", "linear_success")
    if sequence_pattern == "linear_success":
        sequence = ["query_received", "plan_created", "execution_completed", "success"]
    elif sequence_pattern == "error_then_retry_then_success":
        sequence = [
            "query_received",
            "plan_created",
            "execution_error",
            "retry_with_adjusted_parameters",
            "success",
        ]
    else:
        sequence = [
            "query_received",
            "branch_analysis",
            "branch_selection",
            "execution_completed",
            "success",
        ]

    return {
        "title": title,
        "input_query": user_query,
        "scenario": scenario,
        "insight": (
            f"Workflow emphasizes {scenario.get('operation_mode', 'generation')} "
            f"under {scenario.get('risk_profile', 'medium_risk')} conditions "
            f"with {scenario.get('execution_style', 'batch')} execution."
        ),
        "sequence": sequence,
        "expected_outcome": "validated_synthetic_output",
    }


def _planner(user_query: str, use_llm: bool) -> Dict[str, Any]:
    planner_agent = QueryPlannerAgent()
    planned = planner_agent.plan(user_query=user_query, use_llm=use_llm)
    factors = planned.get("factors", {})
    normalized: Dict[str, List[str]] = {}
    for key, value in factors.items():
        if isinstance(value, list):
            normalized[key] = [str(v) for v in value if str(v).strip()]
    planned["factors"] = normalized
    return planned


def _critic_validate(output: Dict[str, Any]) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    if not output.get("title"):
        issues.append("Missing title")
    steps = output.get("sequence", [])
    if not isinstance(steps, list) or not steps:
        issues.append("Sequence is missing")
    step_text = " ".join(steps)
    if "retry" in step_text and "error" not in step_text:
        issues.append("Retry exists without an error state")
    if not steps or steps[-1] != "success":
        issues.append("Sequence does not end in success")
    scenario = output.get("scenario", {})
    if "focus_area" not in scenario:
        issues.append("Scenario missing focus_area")
    if "insight" not in output or len(str(output["insight"])) < 20:
        issues.append("Insight is too weak")
    return len(issues) == 0, issues


def _render_stage(title: str, detail: Any) -> None:
    with st.container(border=True):
        st.markdown(f"### {title}")
        st.json(detail, expanded=True)


def _run_any_query_workflow(user_query: str, run_count: int, use_llm: bool) -> None:
    st.subheader("Any-Query Agentic Workflow")
    st.caption("Planner -> Sampler -> Generator -> Critic -> Memory")

    plan_output = _planner(user_query=user_query, use_llm=use_llm)
    factors = plan_output.get("factors", {})
    _render_stage("1) Planner Agent Output", plan_output)

    samples = []
    for idx in range(run_count):
        scenario = _sample_scenario(factors)
        meta_prompt = _build_meta_prompt(user_query, scenario)
        generated = _generate_generic_output(user_query, scenario)
        valid, critic_notes = _critic_validate(generated)
        memory_record = {
            "timestamp": int(time.time()),
            "run_id": idx + 1,
            "scenario_signature": " | ".join(f"{k}:{v}" for k, v in scenario.items()),
            "accepted": valid,
        }
        samples.append(
            {
                "sampled_scenario": scenario,
                "meta_prompt": meta_prompt,
                "generated_output": generated,
                "critic": {"is_valid": valid, "notes": critic_notes or ["Pass"]},
                "memory": memory_record,
            }
        )

    _render_stage("2-6) Sampler/Generator/Critic/Memory", samples)


def main() -> None:
    st.set_page_config(page_title="Agentic Workflow Simulator", layout="wide")
    st.title("Agentic Workflow Simulator")
    st.caption(
        "A separate route/page that turns any user query into factor insights, "
        "then runs a non-deterministic agent workflow."
    )

    st.info(
        "This page is isolated from your existing pipeline. "
        "It does not depend on fixed schemas like Jira/Trace; factors are derived from query intent."
    )

    user_query = st.text_area(
        "Enter workflow objective",
        value="Generate synthetic operational scenarios for a multi-agent platform with retries and quality checks.",
        height=120,
    )
    use_llm = st.checkbox(
        "Use LLM for planner agent (falls back automatically if unavailable)",
        value=True,
    )
    run_count = st.slider("How many non-deterministic samples", min_value=1, max_value=5, value=3)
    run_workflow = st.button("Run Any-Query Workflow", type="primary", use_container_width=True)

    if run_workflow:
        cleaned = user_query.strip()
        if not cleaned:
            st.warning("Please enter a user query first.")
            return
        _run_any_query_workflow(cleaned, run_count, use_llm)
    else:
        st.write("Provide any query and run the workflow.")


if __name__ == "__main__":
    main()
