"""Sentence extraction and boilerplate detection.

Turns raw resume/JD text into clean comparable sentences, and bundles the JD
sentences with their embeddings/similarity as a `JdSentenceSet`.
"""

import re
from dataclasses import dataclass

import numpy as np

from models import JobPosting

MIN_SENTENCE_TOKENS = 4

_BULLET_PREFIX = re.compile(r"^[\s>#*\-•–—\d.)]+")

# Sentences ending on a function word are split artifacts ("We are looking for an").
_DANGLING_TAIL = re.compile(
    r"\b(a|an|the|and|or|of|to|with|for|in|on|at|as|by|is|are|we)\s*$"
)


def split_sentences(text: str) -> list[str]:
    """Split on newlines (markdown bullets) then nltk-tokenize each line."""
    import nltk

    out: list[str] = []
    for raw_line in (text or "").splitlines():
        line = _BULLET_PREFIX.sub("", raw_line).strip()
        if not line:
            continue
        for sent in nltk.sent_tokenize(line):
            sent = sent.strip()
            if len(sent.split()) >= MIN_SENTENCE_TOKENS:
                out.append(sent)
    return out


def build_jd_sentences(jobs: list[JobPosting]) -> tuple[list[str], list[int]]:
    """Split every job description into sentences, tracking each sentence's job.

    Returns (sentences, job_index_per_sentence)."""
    sentences: list[str] = []
    job_index: list[int] = []
    for i, job in enumerate(jobs):
        for sent in split_sentences(job.description):
            sentences.append(sent)
            job_index.append(i)
    return sentences, job_index


def is_boilerplate(sentence: str, patterns: list[str]) -> bool:
    """True for EEO/legal/benefits lines and dangling sentence-split fragments."""
    s = sentence.lower().strip()
    if _DANGLING_TAIL.search(s):
        return True
    return any(re.search(p, s) for p in patterns)


@dataclass(frozen=True)
class JdSentenceSet:
    """JD sentences with their per-sentence job index, embeddings, and
    row-wise cosine similarity to the resume (one row per JD sentence)."""

    texts: list[str]
    job_index: list[int]
    embeddings: np.ndarray
    similarity: np.ndarray

    def without_boilerplate(self, patterns: list[str]) -> "JdSentenceSet":
        """The same set with EEO/legal/boilerplate sentences dropped — every
        aligned array (texts, job_index, embeddings, similarity) filtered together."""
        keep = [i for i, s in enumerate(self.texts) if not is_boilerplate(s, patterns)]
        return JdSentenceSet(
            [self.texts[i] for i in keep],
            [self.job_index[i] for i in keep],
            self.embeddings[keep],
            self.similarity[keep],
        )
