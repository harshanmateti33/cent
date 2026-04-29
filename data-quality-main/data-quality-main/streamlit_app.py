import json
from typing import Any, Dict, List, Tuple

import streamlit as st
from datasets import load_dataset

from config import REPORT_OUTPUT_PATH
from graph import (
    evaluator_node,
    extract_metadata_node,
    researcher_node,
    thinker_node,
)


def _merge_state(state: Dict[str, Any], update: Dict[str, Any]) -> None:
    for key, value in update.items():
        if key == "errors":
            state.setdefault("errors", [])
            state["errors"].extend(value or [])
        else:
            state[key] = value


def run_agentic_pipeline(
    dataset_name: str,
    split_name: str,
    row_limit: int,
    user_hint: str | None,
) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]]]:
    ds = load_dataset(dataset_name, split=f"{split_name}[:{row_limit}]")

    state: Dict[str, Any] = {
        "dataset": ds,
        "user_hint": user_hint or None,
        "errors": [],
    }
    node_outputs: List[Tuple[str, Dict[str, Any]]] = []

    pipeline = [
        ("extract_metadata", extract_metadata_node),
        ("thinker", thinker_node),
        ("researcher", researcher_node),
        ("evaluator", evaluator_node),
    ]

    for node_name, node_fn in pipeline:
        out = node_fn(state)
        node_outputs.append((node_name, out))
        _merge_state(state, out)

    return state, node_outputs


def _save_report(state: Dict[str, Any]) -> None:
    report = {
        "thinker_output": state.get("thinker_output", {}),
        "researcher_output": state.get("researcher_output", {}),
        "per_metric_results": state.get("per_metric_results", []),
        "evaluator_output": state.get("evaluator_output", {}),
        "errors": state.get("errors", []),
    }
    for r in report["per_metric_results"]:
        r.pop("generated_code", None)
    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)


def main() -> None:
    st.set_page_config(page_title="SynAgent UI", layout="wide")
    st.title("SynAgent - Synthetic Data Audit")
    st.caption("Dynamic node-by-node execution UI (metadata -> thinker -> researcher -> evaluator)")

    with st.sidebar:
        st.header("Run Settings")
        dataset_name = st.text_input("Dataset name", value="ag_news")
        split_name = st.text_input("Split", value="train")
        row_limit = st.slider("Rows", min_value=50, max_value=5000, value=500, step=50)
        user_hint = st.text_input("Optional hint", value="")
        run_clicked = st.button("Run Pipeline", type="primary", use_container_width=True)

    if not run_clicked:
        st.info("Configure settings and click Run Pipeline.")
        return

    state: Dict[str, Any] = {}
    node_outputs: List[Tuple[str, Dict[str, Any]]] = []

    status = st.status("Running agentic pipeline...", expanded=True)
    try:
        with status:
            st.write("Loading dataset and executing nodes...")
            state, node_outputs = run_agentic_pipeline(
                dataset_name=dataset_name,
                split_name=split_name,
                row_limit=row_limit,
                user_hint=user_hint.strip() or None,
            )
            _save_report(state)
            st.write(f"Report saved to `{REPORT_OUTPUT_PATH}`")
        status.update(label="Pipeline completed", state="complete", expanded=False)
    except Exception as exc:
        status.update(label="Pipeline failed", state="error", expanded=True)
        st.exception(exc)
        return

    st.subheader("Node Outputs")
    node_tabs = st.tabs(["Metadata", "Thinker", "Researcher", "Evaluator", "Errors", "Raw State"])
    node_map = {name: payload for name, payload in node_outputs}

    with node_tabs[0]:
        st.json(node_map.get("extract_metadata", {}))
    with node_tabs[1]:
        st.json(node_map.get("thinker", {}))
    with node_tabs[2]:
        st.json(node_map.get("researcher", {}))
    with node_tabs[3]:
        st.json(node_map.get("evaluator", {}))
        per_metric = state.get("per_metric_results", [])
        if per_metric:
            st.write("Per-metric summary")
            st.dataframe(
                [
                    {
                        "metric_name": r.get("metric_name"),
                        "anomalous_row_count": r.get("anomalous_row_count"),
                        "error": r.get("error"),
                    }
                    for r in per_metric
                ],
                use_container_width=True,
            )
    with node_tabs[4]:
        errors = state.get("errors", [])
        if errors:
            for e in errors:
                st.error(e)
        else:
            st.success("No pipeline errors recorded.")
    with node_tabs[5]:
        safe_state = dict(state)
        safe_state["dataset"] = f"<HF Dataset rows={len(state['dataset'])}>"
        st.json(safe_state)


if __name__ == "__main__":
    main()
