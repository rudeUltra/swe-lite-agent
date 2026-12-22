"""Pure pieces of hybrid search: reciprocal rank fusion, the full-text query, vector literals.

Hybrid = two retrievers that fail differently, merged:
  - vector search (embeddings) finds the same MEANING in different words
    ("wrong middle element" ~ "median incorrect"),
  - full-text search finds the same exact WORDS that embeddings blur
    (identifiers like `parse_date`, error names like `InsufficientStock`).
"""

import re
from collections.abc import Hashable, Sequence

RRF_K = 60  # standard constant from the original RRF paper (Cormack et al., 2009)
MAX_QUERY_TERMS = 40
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]{2,}")  # Postgres' parser also splits on "_"


def rrf_merge[K: Hashable](
    rankings: Sequence[Sequence[K]], k: int = RRF_K
) -> list[tuple[K, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank of d), rank from 1.

    Only ranks are used, never the raw scores, so a cosine distance and a text-match score
    (different scales) can be combined without any calibration. A document ranked well by
    BOTH retrievers beats one ranked first by only one of them. Ties: best single rank first.
    """
    scores: dict[K, float] = {}
    best_rank: dict[K, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]]))


def text_query(text: str, max_terms: int = MAX_QUERY_TERMS) -> str | None:
    """An OR full-text query (`a | b | c`) for Postgres `to_tsquery`, or None if no words.

    OR, not AND: an issue is a paragraph, and requiring every word would match nothing.
    Ranking (ts_rank_cd) then prefers documents that match more, and rarer, terms.
    Only [A-Za-z0-9] words go into the query, so user text can't inject tsquery syntax.
    """
    seen: dict[str, None] = {}
    for word in _WORD.findall(text):
        seen.setdefault(word.lower(), None)
        if len(seen) == max_terms:
            break
    return " | ".join(seen) or None


def vector_literal(vector: Sequence[float]) -> str:
    """pgvector's text format, e.g. '[0.1,0.2]', cast with ::vector in SQL."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"
