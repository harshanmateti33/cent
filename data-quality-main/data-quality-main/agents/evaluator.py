"""
evaluator.py — EvaluatorAgent (Transparent Edition)

3-phase agentic loop:
  Phase 1  — Select the 5 most computable metrics (with explicit selection reason)
  Phase 2  — For each metric:
               a. Generate Python code (printed to console)
               b. exec() it with df/pd/np/scipy_stats in scope
               c. Capture stdout + anomalous_indices
               d. Format anomalous rows as human-readable narratives
               e. Interpret the result with a targeted LLM call that references
                  actual row numbers and content
  Phase 3  — Synthesise a final evidence-backed verdict
"""

import contextlib
import io
import json
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from typing import Any, Dict, List, Optional

from base import BaseAgent
from config import MAX_ROWS_FOR_EVAL


class EvaluatorAgent(BaseAgent):

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────

    def _detect_identifier_cols(self, df: pd.DataFrame) -> List[str]:
        """
        Detect columns that look like unique identifiers (id, key, uuid, …).
        These will be shown first in row narratives.
        """
        id_keywords = {"id", "key", "uuid", "index", "no", "num", "code", "ref", "serial"}
        found = []
        for col in df.columns:
            if any(kw in col.lower() for kw in id_keywords):
                found.append(col)
        return found

    def _format_row_narrative(
        self,
        df: pd.DataFrame,
        indices: List[int],
        id_cols: List[str],
        max_val_len: int = 90,
    ) -> List[str]:
        """
        Format each anomalous row as a single readable string:
          Row 42 | id=XYZ | label=3 | text='Wall St. Bears...'
        """
        narratives = []
        for i in indices[:15]:
            if not (0 <= i < len(df)):
                continue
            row = df.iloc[i]
            parts = [f"Row {i}"]

            # Show identifier columns first
            for col in id_cols:
                val = str(row.get(col, ""))
                parts.append(f"{col}={val!r}")

            # Then all other columns
            for col in df.columns:
                if col in id_cols:
                    continue
                val = str(row[col])
                if len(val) > max_val_len:
                    val = val[:max_val_len - 3] + "..."
                parts.append(f"{col}={val!r}")

            narratives.append(" | ".join(parts))
        return narratives

    # ──────────────────────────────────────────────────────────────────
    # Phase 1 — Metric selection (with selection reasoning)
    # ──────────────────────────────────────────────────────────────────

    def _select_metrics(
        self,
        proposed_metrics: List[Dict],
        column_profiles: List[Dict],
    ) -> List[Dict]:
        """
        Ask the LLM to select the 5 most practically computable metrics,
        and explain WHY each one was chosen over the others.
        """
        col_names = [c.get("name") for c in column_profiles]

        prompt = f"""You are a data-quality engineer selecting which metrics to actually compute.

Proposed metrics from the Research Agent:
{json.dumps(proposed_metrics, indent=2)}

Available DataFrame columns: {col_names}

Select the 5 metrics that are MOST COMPUTABLE on a pandas DataFrame right now
(require only pandas/numpy/scipy — no external ground-truth dataset).
Prefer metrics that can surface row-level anomalies.

For each selected metric, provide a short "selection_reason" (1-2 sentences) explaining:
  - why it was chosen over the others
  - which specific aspect of data quality it will reveal

Return ONLY valid JSON, no markdown:
{{
  "selected_metrics": [
    {{
      "name": "<exact metric_name from the list above>",
      "selection_reason": "<why this metric was chosen and what it will reveal>"
    }}
  ]
}}"""

        raw    = self.call_llm(prompt)
        parsed = self.parse_json(raw)
        items  = parsed.get("selected_metrics", [])

        if not items or not isinstance(items, list):
            return [{"name": m.get("metric_name"), "selection_reason": "auto-selected"} for m in proposed_metrics[:5]]

        # Build final list: full metric object + selection_reason attached
        name_to_meta = {m.get("metric_name", "").lower(): m for m in proposed_metrics}
        result = []
        for item in items[:5]:
            name   = item.get("name", "")
            reason = item.get("selection_reason", "")
            meta   = name_to_meta.get(name.lower(), {"metric_name": name})
            meta   = dict(meta)  # copy
            meta["selection_reason"] = reason
            result.append(meta)

        return result if result else proposed_metrics[:5]

    # ──────────────────────────────────────────────────────────────────
    # Phase 2a — Code generation
    # ──────────────────────────────────────────────────────────────────

    def _generate_metric_code(
        self,
        df: pd.DataFrame,
        metric: Dict,
        column_profiles: List[Dict],
    ) -> str:
        col_info = json.dumps(
            [
                {
                    "name"         : c.get("name"),
                    "dtype"        : c.get("inferred_dtype"),
                    "null_pct"     : c.get("null_pct"),
                    "unique_count" : c.get("unique_count"),
                }
                for c in column_profiles
            ],
            indent=2,
        )

        try:
            sample_str = df.head(5).to_string(max_cols=10)
        except Exception:
            sample_str = "(unavailable)"

        try:
            stats_str = df.describe(include="all").to_string(max_cols=10)
        except Exception:
            stats_str = "(unavailable)"

        prompt = f"""You are a Python data scientist. Write executable Python code to compute the following metric.

Metric Name       : {metric.get('metric_name')}
Metric Description: {metric.get('description')}
Execution Hint    : {metric.get('execution_hint')}

Available in scope: df (pandas DataFrame), pd, np, scipy_stats

DataFrame schema:
{col_info}

Sample data (first 5 rows):
{sample_str}

Descriptive statistics:
{stats_str}

RULES:
1. Write ONLY executable Python. No markdown, no explanations.
2. Use only: df, pd, np, scipy_stats
3. At the end, set: anomalous_indices = [<list of integer row indices that are suspicious>]
   If no anomalies, set anomalous_indices = []
4. Always print labelled results:
       print("METRIC_VALUE:", <the main numeric result>)
       print("ANOMALOUS_ROWS:", anomalous_indices[:20])
5. Wrap risky operations in try/except and print the error on failure.
6. Do NOT call sys.exit().

Write the code now (raw Python only):"""

        raw_code = self.call_llm(prompt)
        raw_code = re.sub(
            r"```(?:python)?\s*\n?(.*?)\n?\s*```",
            r"\1",
            raw_code,
            flags=re.DOTALL,
        ).strip()
        return raw_code

    # ──────────────────────────────────────────────────────────────────
    # Phase 2b — Code execution
    # ──────────────────────────────────────────────────────────────────

    def _execute_code(self, df: pd.DataFrame, code: str) -> Dict[str, Any]:
        buf = io.StringIO()
        local_ns: Dict[str, Any] = {
            "df"              : df.copy(),
            "pd"              : pd,
            "np"              : np,
            "scipy_stats"     : scipy_stats,
            "anomalous_indices": [],
        }

        try:
            with contextlib.redirect_stdout(buf):
                exec(code, local_ns)  # noqa: S102

            raw_anomalous = local_ns.get("anomalous_indices", [])
            if hasattr(raw_anomalous, "tolist"):
                raw_anomalous = raw_anomalous.tolist()
            try:
                anomalous = [int(i) for i in raw_anomalous]
            except (TypeError, ValueError):
                anomalous = []

            return {
                "success"          : True,
                "output"           : buf.getvalue(),
                "anomalous_indices": anomalous[:50],
                "error"            : None,
            }

        except Exception as exc:
            return {
                "success"          : False,
                "output"           : buf.getvalue(),
                "anomalous_indices": [],
                "error"            : str(exc),
            }

    # ──────────────────────────────────────────────────────────────────
    # Phase 2c — Human-readable interpretation with row references
    # ──────────────────────────────────────────────────────────────────

    def _interpret_metric(
        self,
        metric_name: str,
        metric_description: str,
        exec_output: str,
        anomalous_narratives: List[str],
        exec_error: Optional[str],
    ) -> str:
        """
        Ask the LLM to write a 3-4 sentence human explanation of what the
        metric found. It MUST reference specific row numbers and content.
        """
        # Cap to 5 rows max — more than that triggers OpenRouter loop detection
        capped_narratives = anomalous_narratives[:5]
        rows_block = (
            "\n".join(f"  {n}" for n in capped_narratives)
            if capped_narratives
            else "  (none flagged)"
        )

        error_note = f"NOTE: execution raised an error: {exec_error}" if exec_error else ""

        prompt = (
            f"You are a data quality analyst. Interpret the metric result below in 3-5 sentences.\n"
            f"Metric: {metric_name} — {metric_description}\n\n"
            f"Execution output:\n{(exec_output or '(none)')[:600]}\n"
            f"{error_note}\n\n"
            f"Up to 5 flagged rows:\n{rows_block}\n\n"
            f"Write prose only (no JSON). Cite actual numbers and row content. "
            f"Explain what was found, why flagged rows are suspicious, and severity."
        )

        try:
            result = self.call_llm(prompt, fallback="(interpretation unavailable)")
            return result or "(interpretation unavailable)"
        except Exception as exc:
            return f"(interpretation failed: {exc})"

    # ──────────────────────────────────────────────────────────────────
    # Phase 3 — Final synthesis
    # ──────────────────────────────────────────────────────────────────

    def _synthesise_report(
        self,
        per_metric_results: List[Dict],
        thinker_out: Dict,
        df_shape: tuple,
    ) -> Dict[str, Any]:
        domain = thinker_out.get("domain", {}).get("name", "unknown")

        # Build compact evidence block — keep short to avoid loop detection
        evidence_blocks = []
        for r in per_metric_results:
            # Take at most 2 row narratives per metric in this prompt
            sample_rows = r.get("anomalous_row_narratives", [])[:2]
            evidence_blocks.append({
                "metric"           : r["metric_name"],
                "exec_output"      : (r.get("execution_output") or "")[:250],
                "interpretation"   : r.get("metric_interpretation", "")[:250],
                "anomalous_count"  : r["anomalous_row_count"],
                "sample_rows"      : sample_rows,
                "error"            : r.get("error"),
            })

        prompt = f"""You are the Final Synthesis Engine of a Synthetic Data Audit System.

Dataset domain  : {domain}
DataFrame shape : {df_shape[0]} rows × {df_shape[1]} columns

Per-metric evidence (from actual Python execution + row-level analysis):
{json.dumps(evidence_blocks, indent=2)}

Produce a comprehensive, evidence-backed audit verdict.
- Cite actual numbers from execution outputs.
- Reference specific row numbers and their content when identifying failure cases.
- Never invent statistics that are not present in the evidence above.

Return ONLY valid JSON — no markdown:

{{
  "evaluated_metrics": ["<list of metric names computed>"],
  "dataset_level_evidence": "<overall findings with actual numbers from execution — e.g. '23% null rate observed, class imbalance ratio 3.2:1'>",
  "sample_level_inconsistencies": "<describe specific row patterns — reference row numbers and actual content>",
  "failure_cases": "<specific rows/ranges that failed — e.g. 'Rows 12, 45, 203 have label=3 with text about sports but dataset is labeled finance'>",
  "statistical_justification": "<empirical summary with numbers supporting the verdict>",
  "risk_by_metric": [
    {{
      "metric"     : "<metric_name>",
      "finding"    : "<what was found — cite numbers and row references>",
      "risk_level" : "<LOW|MEDIUM|HIGH>",
      "why"        : "<1 sentence explaining why this risk level was assigned>"
    }}
  ],
  "final_verdict"     : "<SAFE|USABLE_WITH_CAUTION|UNSAFE>",
  "verdict_reasoning" : "<2-3 sentences with evidence backing the verdict — reference specific rows and metrics>"
}}"""

        raw = self.call_llm(prompt)
        return self.parse_json(raw)

    # ──────────────────────────────────────────────────────────────────
    # Main entry point
    # ──────────────────────────────────────────────────────────────────

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        researcher_out = state.get("researcher_output", {})
        thinker_out    = state.get("thinker_output", {})
        raw_metadata   = state.get("raw_metadata", {})
        dataset        = state.get("dataset")

        if not researcher_out:
            return {
                "evaluator_output"  : {},
                "per_metric_results": [],
                "errors"            : ["Evaluator: researcher_output missing."],
            }
        if dataset is None:
            return {
                "evaluator_output"  : {},
                "per_metric_results": [],
                "errors"            : ["Evaluator: dataset missing from state."],
            }

        # Convert + cap size
        df = dataset.to_pandas()
        original_len = len(df)
        if original_len > MAX_ROWS_FOR_EVAL:
            df = df.sample(MAX_ROWS_FOR_EVAL, random_state=42).reset_index(drop=True)
            print(f"[EVALUATOR] Dataset capped: {original_len} → {MAX_ROWS_FOR_EVAL} rows.")

        column_profiles  = raw_metadata.get("columns", [])
        proposed_metrics = researcher_out.get("proposed_metrics", [])
        id_cols          = self._detect_identifier_cols(df)

        if id_cols:
            print(f"[EVALUATOR] Detected identifier columns: {id_cols}")
        else:
            print(f"[EVALUATOR] No explicit ID columns found — will use row index as identifier.")

        if not proposed_metrics:
            return {
                "evaluator_output"  : {},
                "per_metric_results": [],
                "errors"            : ["Evaluator: no proposed metrics from researcher."],
            }

        # ── Phase 1: Select metrics ──────────────────────────────────
        print("\n[EVALUATOR] ── Phase 1: Selecting metrics ──")
        selected_metrics = self._select_metrics(proposed_metrics, column_profiles)

        print(f"\n[EVALUATOR] Selected {len(selected_metrics)} metrics:")
        for m in selected_metrics:
            print(f"[EVALUATOR]   ✓ {m.get('metric_name')}")
            print(f"[EVALUATOR]     Why: {m.get('selection_reason', '')}")

        # ── Phase 2: Compute each metric ────────────────────────────
        per_metric_results: List[Dict] = []

        for idx, metric in enumerate(selected_metrics, 1):
            name        = metric.get("metric_name", "unknown")
            description = metric.get("description", "")

            print(f"\n[EVALUATOR] ── Phase 2 [{idx}/{len(selected_metrics)}]: '{name}' ──")

            # 2a: generate code
            print(f"[EVALUATOR]   🔧 Generating Python code...")
            code = self._generate_metric_code(df, metric, column_profiles)
            n_lines = len(code.splitlines())
            print(f"[EVALUATOR]   📄 Generated {n_lines} lines. Code preview:")
            for line in code.splitlines()[:8]:
                print(f"[EVALUATOR]      {line}")
            if n_lines > 8:
                print(f"[EVALUATOR]      ... ({n_lines - 8} more lines)")

            # 2b: execute
            print(f"[EVALUATOR]   ▶  Executing...")
            exec_result = self._execute_code(df, code)

            if exec_result["error"]:
                print(f"[EVALUATOR]   ✗ Execution error: {exec_result['error']}")
            else:
                print(f"[EVALUATOR]   ✓ Execution succeeded. Output:")
                for line in (exec_result["output"] or "").strip().splitlines():
                    print(f"[EVALUATOR]      {line}")

            anomalous_indices  = exec_result["anomalous_indices"]
            print(f"[EVALUATOR]   🔍 Anomalous rows detected: {len(anomalous_indices)}")
            if anomalous_indices:
                print(f"[EVALUATOR]   Row indices: {anomalous_indices[:20]}")

            # 2c: format row narratives
            narratives = self._format_row_narrative(df, anomalous_indices, id_cols)
            if narratives:
                print(f"[EVALUATOR]   Flagged row details:")
                for n in narratives[:5]:
                    print(f"[EVALUATOR]     ⚠  {n}")

            # 2d: LLM interpretation
            print(f"[EVALUATOR]   💬 Interpreting result...")
            interpretation = self._interpret_metric(
                name, description,
                exec_result["output"] or "",
                narratives,
                exec_result["error"],
            )
            print(f"[EVALUATOR]   📋 {interpretation[:300]}")

            # Fetch actual anomalous row dicts for JSON report
            try:
                valid_idx = [i for i in anomalous_indices if 0 <= i < len(df)][:10]
                anomalous_samples = (
                    df.iloc[valid_idx].fillna("NULL").to_dict(orient="records")
                    if valid_idx else []
                )
            except Exception:
                anomalous_samples = []

            per_metric_results.append({
                "metric_name"            : name,
                "metric_type"            : metric.get("metric_type", "other"),
                "description"            : description,
                "selection_reason"       : metric.get("selection_reason", ""),
                "source_influence"       : metric.get("source_influence", ""),
                "execution_output"       : exec_result["output"] or "(no output)",
                "generated_code"         : code,
                "error"                  : exec_result["error"],
                "anomalous_row_count"    : len(anomalous_indices),
                "anomalous_row_indices"  : anomalous_indices[:20],
                "anomalous_row_narratives": narratives,
                "anomalous_samples"      : anomalous_samples,
                "metric_interpretation"  : interpretation,
            })

        # ── Phase 3: Final synthesis ─────────────────────────────────
        print(f"\n[EVALUATOR] ── Phase 3: Synthesising final verdict ──")
        final_report = self._synthesise_report(per_metric_results, thinker_out, df.shape)

        if final_report.get("_parse_error"):
            return {
                "evaluator_output"  : final_report,
                "per_metric_results": per_metric_results,
                "errors"            : ["Evaluator: JSON parse failed in final synthesis."],
            }

        verdict = final_report.get("final_verdict", "UNKNOWN")
        print(f"[EVALUATOR] ✓ Final verdict: {verdict}")

        return {
            "evaluator_output"  : final_report,
            "per_metric_results": per_metric_results,
            "errors"            : [],
        }