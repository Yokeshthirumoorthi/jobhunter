"""Algorithmic keyword-phrase extraction (YAKE) for the report's §3."""

import re

_GENERIC_TOKENS = {
    "experience", "role", "team", "teams", "work", "year", "years", "skill",
    "skills", "ability", "strong", "related", "duties", "project", "projects",
    "knowledge", "good", "excellent", "required", "preferred", "plus",
}


def tokens(text: str) -> set[str]:
    """The set of lowercased alphanumeric tokens in `text`."""
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def phrase_candidates(text: str, pool_size: int = 40) -> list[str]:
    """Raw multi-word YAKE candidates — the pool the LLM reviewer curates from."""
    import yake

    extractor = yake.KeywordExtractor(n=3, top=pool_size)
    out: list[str] = []
    seen: set[str] = set()
    for phrase, _score in sorted(extractor.extract_keywords(text), key=lambda x: x[1]):
        if len(phrase.split()) < 2 or phrase.lower() in seen:
            continue
        out.append(phrase)
        seen.add(phrase.lower())
    return out


def extract_phrases(text: str, top_n: int, stop_tokens: set[str]) -> list[str]:
    """Algorithmic fallback: multi-word domain phrases; single words and
    phrases made only of generic/stop tokens are dropped."""
    out: list[str] = []
    seen: set[str] = set()
    for phrase in phrase_candidates(text, pool_size=max(top_n * 8, 40)):
        toks = tokens(phrase)
        if not toks or phrase.lower() in seen:
            continue
        if toks <= stop_tokens or toks <= _GENERIC_TOKENS:
            continue
        out.append(phrase)
        seen.add(phrase.lower())
        if len(out) >= top_n:
            break
    return out
