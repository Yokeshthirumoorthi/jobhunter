"""Optional LLM finishing pass — curate phrases and label themes via OpenRouter.

Never lets the LLM break the pipeline: any failure returns None and the caller
falls back to the algorithmic output.
"""

import json
import os
import sys

from openai import OpenAI

from config_loader import AnalyzeConfig
from models import LlmContext, LlmReview, ThemeInput

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def llm_enabled(analyze_cfg: AnalyzeConfig) -> bool:
    """True only when the LLM review is enabled in config AND an API key is set."""
    return bool(analyze_cfg.llm_review) and bool(os.environ.get("OPENROUTER_API_KEY"))


def _review_prompt(candidates: list[str], theme_inputs: list[ThemeInput],
                   context: LlmContext) -> str:
    """The OpenRouter prompt: raw candidate phrases + clustered themes to curate."""
    themes_block = "\n".join(
        f"- Theme {t.id}: {t.representative}"
        + "".join(f"\n    e.g. {ex}" for ex in t.examples)
        for t in theme_inputs
    )
    candidates_block = "\n".join(f"- {c}" for c in candidates) or "(none)"
    return (
        f"You are reviewing keyword phrases and theme summaries extracted from "
        f"{context.n_jobs} \"{context.search_term}\" job descriptions. The goal "
        f"is to help a candidate tailor their resume to this role.\n\n"
        f"CANDIDATE PHRASES (raw, noisy — extracted by a keyword algorithm):\n"
        f"{candidates_block}\n\n"
        f"THEMES (raw representative sentences from clustering):\n{themes_block}\n\n"
        f"Tasks:\n"
        f"1. From the candidate phrases, keep ONLY genuine skills, technologies, and "
        f"responsibilities relevant to the role. Drop company names, city/location "
        f"names, legal/EEO/application boilerplate, and generic filler. Return up to "
        f"{context.top_phrases} phrases, most useful first.\n"
        f"2. For each theme, write a concise skill label of 3-7 words capturing the "
        f"underlying responsibility or skill area — not the raw sentence.\n\n"
        f"Respond with ONLY a JSON object of the form: "
        f'{{"phrases": ["phrase", ...], '
        f'"themes": [{{"id": <int>, "label": "<short label>"}}, ...]}}'
    )


def llm_review(
    candidates: list[str],
    theme_inputs: list[ThemeInput],
    context: LlmContext,
    model: str,
) -> LlmReview | None:
    """One OpenRouter call: curate phrases + label themes. Returns None on any failure."""
    try:
        client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=os.environ["OPENROUTER_API_KEY"],
        )
        resp = client.chat.completions.create(
            model=model,
            max_tokens=2048,
            messages=[{"role": "user",
                       "content": _review_prompt(candidates, theme_inputs, context)}],
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        return LlmReview(
            phrases=[str(p) for p in data.get("phrases", []) if str(p).strip()],
            labels={int(t["id"]): str(t["label"]) for t in data.get("themes", [])},
        )
    except Exception as exc:  # noqa: BLE001 — never let the LLM break the pipeline
        print(f"LLM review failed ({type(exc).__name__}: {exc}); "
              "using algorithmic output.", file=sys.stderr)
        return None
