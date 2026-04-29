import json
import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, Tuple

from base import BaseAgent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities.arxiv import ArxivAPIWrapper


class ResearchAgent(BaseAgent):
    """
    The Research Agent identifies how similar datasets are evaluated in real
    research, proposes 10-15 VALID evaluation metrics tailored to the dataset
    profile, and returns a structured JSON.

    It uses DuckDuckGo, Wikipedia, and Arxiv to ground its metric proposals
    in actual published evaluation practices — and reports exactly what it
    found from each source.
    """

    def __init__(self, model: str | None = None, temperature: float | None = None):
        kwargs = {}
        if model is not None:
            kwargs["model"] = model
        if temperature is not None:
            kwargs["temperature"] = temperature
        super().__init__(**kwargs)

        try:
            self.search_tool = DuckDuckGoSearchRun()
        except Exception:
            self.search_tool = None

        try:
            self.wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
        except Exception:
            self.wikipedia = None

        try:
            self.arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper())
        except Exception:
            self.arxiv = None

    # ------------------------------------------------------------------
    # Internal: run one tool with full verbose logging
    # ------------------------------------------------------------------

    def _safe_run(
        self,
        tool,
        query: str,
        label: str,
        char_limit: int = 1500,
    ) -> Tuple[str, str]:
        """
        Run a single research tool, print what it's doing and what it found,
        and return (full_text, short_excerpt) for display.
        """
        print(f"\n[RESEARCHER]   📡 {label}")
        print(f"[RESEARCHER]      Query : \"{query}\"")

        if tool is None:
            msg = f"[{label}] Tool not initialised — skipped."
            print(f"[RESEARCHER]      ⚠  Tool not available.")
            return msg, ""

        try:
            result = tool.run(query)
            excerpt = result[:300].replace("\n", " ").strip()
            print(f"[RESEARCHER]      ✓ Received {len(result)} chars")
            print(f"[RESEARCHER]      Preview : {excerpt!r}")
            return result[:char_limit], excerpt
        except Exception as exc:
            msg = f"[{label}] Failed: {exc}"
            print(f"[RESEARCHER]      ✗ Error: {exc}")
            return msg, ""

    # ------------------------------------------------------------------
    # Internal: gather grounding context from all three sources
    # ------------------------------------------------------------------

    def _gather_context(
        self, domain: str, dataset_type: str, column_summary: str
    ) -> Dict[str, Any]:
        """
        Fire three information-gathering queries in sequence, log every
        step, and return both the combined prompt text AND a structured
        dict of source excerpts for display in the report.
        """
        search_query = (
            f"{domain} {dataset_type} synthetic dataset quality evaluation metrics"
        )
        arxiv_query = (
            f"synthetic data evaluation metrics {domain} machine learning fidelity"
        )
        wiki_query = f"{domain} machine learning dataset evaluation benchmark"

        web_full,   web_excerpt   = self._safe_run(
            self.search_tool, search_query, "DuckDuckGo Web Search"
        )
        wiki_full,  wiki_excerpt  = self._safe_run(
            self.wikipedia,   wiki_query,   "Wikipedia",   char_limit=1200
        )
        arxiv_full, arxiv_excerpt = self._safe_run(
            self.arxiv,       arxiv_query,  "Arxiv Papers", char_limit=2000
        )

        combined_text = (
            f"## Web Search Results\n{web_full}\n\n"
            f"## Wikipedia Summary\n{wiki_full}\n\n"
            f"## Arxiv Research Papers\n{arxiv_full}\n\n"
            f"## Dataset Column Profile\n{column_summary}"
        )

        sources = {
            "duckduckgo": {
                "query"  : search_query,
                "excerpt": web_excerpt,
            },
            "wikipedia": {
                "query"  : wiki_query,
                "excerpt": wiki_excerpt,
            },
            "arxiv": {
                "query"  : arxiv_query,
                "excerpt": arxiv_excerpt,
            },
        }

        return {"text": combined_text, "sources": sources}

    # ------------------------------------------------------------------
    # Prompt builder
    # ------------------------------------------------------------------

    def build_prompt(
        self, thinker_output: Dict[str, Any], external_context: str
    ) -> str:
        domain       = thinker_output.get("domain", {}).get("name", "general")
        dataset_type = thinker_output.get("dataset_type", "tabular")

        return f"""You are the Research Agent in a Synthetic Data Audit System.

You have just gathered real research context from DuckDuckGo, Wikipedia, and Arxiv (see below).
Your job: propose 10-15 concrete, COMPUTABLE evaluation metrics for this dataset.

Dataset Domain  : {domain}
Dataset Type    : {dataset_type}

Full Thinker Profile:
{json.dumps(thinker_output, indent=2)}

External Research Context (what the tools actually returned):
{external_context}

For EVERY metric you propose:
- "source_influence" must explicitly say which tool (DuckDuckGo/Wikipedia/Arxiv) and what specific
  finding, paper title, or concept from the retrieved text influenced this metric choice.
- "execution_hint" must be concrete Python/pandas/scipy steps that reference actual column names.

Return ONLY valid JSON — no markdown, no extra text:

{{
  "proposed_metrics": [
    {{
      "metric_name": "<short name>",
      "metric_type": "<distribution|label_noise|semantic_consistency|domain_specific|utility|privacy|other>",
      "description": "<what this metric measures>",
      "reasoning": "<why this metric matters for this specific dataset>",
      "source_influence": "<which tool returned what — e.g. 'Arxiv paper on GAN evaluation suggests FID; Wikipedia on classification benchmarks mentions class balance'>",
      "execution_hint": "<concrete Python/pandas/scipy steps with actual column names>"
    }}
  ],
  "research_summary": "<2-3 sentence summary citing the most relevant findings from the tools above>"
}}"""

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        thinker_out = state.get("thinker_output", {})

        if not thinker_out:
            return {
                "researcher_output": {},
                "errors": ["Researcher: thinker_output missing — skipping research step."],
            }

        raw_meta = state.get("raw_metadata", {})
        column_summary = "\n".join(
            f"  • {c.get('name')} ({c.get('inferred_dtype')}, "
            f"{c.get('null_pct', 0):.1f}% null, {c.get('unique_count', '?')} unique)"
            for c in raw_meta.get("columns", [])
        )

        domain       = thinker_out.get("domain", {}).get("name", "general")
        dataset_type = thinker_out.get("dataset_type", "tabular")

        print(f"\n[RESEARCHER] Domain='{domain}', Type='{dataset_type}'")
        print(f"[RESEARCHER] Firing 3 research tool calls...")

        context_data = self._gather_context(domain, dataset_type, column_summary)

        print(f"\n[RESEARCHER] Sending research context to LLM for metric proposal...")
        prompt        = self.build_prompt(thinker_out, context_data["text"])
        response_text = self.call_llm(prompt)
        result        = self.parse_json(response_text)

        if result.get("_parse_error"):
            return {
                "researcher_output": result,
                "errors": ["Researcher: JSON parse failed — raw stored in researcher_output.raw"],
            }

        # Attach the raw source data so main.py can display it
        result["research_context"] = context_data["sources"]

        n = len(result.get("proposed_metrics", []))
        print(f"[RESEARCHER] ✓ Proposed {n} metrics.")

        return {
            "researcher_output": result,
            "errors": [],
        }
