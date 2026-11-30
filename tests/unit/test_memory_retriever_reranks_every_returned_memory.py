"""The retriever's cross-encoder rerank scores every memory it is handed.

The prompt budget trims the returned list from its end. While only the first 15 memories were
reranked, a memory the scorer had placed 16th or later kept that place however well it matched the
query, and the budget cut it. These tests run the deployed ``_maybe_cross_encoder_rerank`` with a
stand-in scoring model.
"""
import asyncio

import pytest

from memory.memory_retriever import MemoryRetriever


class _MatchScorer:
    """Scores a pair high when the document contains the marker word."""

    def __init__(self):
        self.pairs_seen = 0

    def predict(self, pairs):
        self.pairs_seen = len(pairs)
        return [9.0 if "lighthouse" in doc else -3.0 for _query, doc in pairs]


@pytest.fixture
def scorer(monkeypatch):
    s = _MatchScorer()
    monkeypatch.setattr(MemoryRetriever, "_cross_encoder", s)
    return s


def _memories(n, match_at):
    """n memories in scorer order (final_score falling); the one at `match_at` matches the query."""
    out = []
    for i in range(n):
        text = "the lighthouse keeper story" if i == match_at else f"unrelated note {i}"
        out.append({"id": f"m{i}", "content": text, "final_score": 0.60 - 0.01 * i})
    return out


def _rerank(memories):
    r = MemoryRetriever(corpus_manager=object(), chroma_store=None)
    return asyncio.run(r._maybe_cross_encoder_rerank(memories, "what was the lighthouse story"))


def test_a_matching_memory_behind_position_fifteen_moves_to_the_front(scorer):
    out = _rerank(_memories(25, match_at=22))
    assert out[0]["id"] == "m22"
    assert scorer.pairs_seen == 25


def test_every_memory_carries_a_cross_encoder_score(scorer):
    out = _rerank(_memories(25, match_at=3))
    assert len(out) == 25
    assert all("cross_encoder_score" in m for m in out)
    assert [m["final_score"] for m in out] == sorted((m["final_score"] for m in out), reverse=True)


def test_no_memory_is_dropped_or_repeated(scorer):
    out = _rerank(_memories(31, match_at=30))
    assert sorted(m["id"] for m in out) == sorted(f"m{i}" for i in range(31))


def test_without_a_scoring_model_the_order_is_unchanged(monkeypatch):
    monkeypatch.setattr(MemoryRetriever, "_cross_encoder", False)
    mems = _memories(20, match_at=19)
    assert [m["id"] for m in _rerank(mems)] == [f"m{i}" for i in range(20)]
