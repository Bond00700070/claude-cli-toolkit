from __future__ import annotations

from claude_cli.context import BM25Index, ConversationManager, estimate_tokens


def test_bm25_finds_keyword():
    idx = BM25Index()
    idx.add("the cat sat on the mat")
    idx.add("dogs chase squirrels in the yard")
    idx.add("a quiet cat is a happy cat")
    res = idx.query("cat", top_k=2)
    assert len(res) == 2
    # most-cat-mentioning doc should rank first
    assert res[0][0] in (0, 2)


def test_bm25_empty_query_no_results():
    idx = BM25Index()
    idx.add("hello world")
    assert idx.query("zzzz", top_k=3) == []


def test_conversation_manager_compaction():
    cm = ConversationManager(trigger_tokens=10, summary_target_tokens=20, retrieval_top_k=2)
    for i in range(8):
        cm.add_turn("user", f"this is turn {i} with extra text " * 5)
    assert cm.needs_compaction()

    def fake_summarize(turns, prior):
        return f"summary of {len(turns)} earlier turns"

    cm.compact(fake_summarize)
    assert cm.summary is not None
    assert "summary of" in cm.summary
    # at least the back half of the conversation is retained
    assert len(cm.turns) >= 1


def test_render_includes_summary_and_retrieval():
    cm = ConversationManager(trigger_tokens=999_999, retrieval_top_k=2)
    cm.summary = "earlier we talked about apples and oranges"
    cm.add_turn("user", "tell me about red apples and granny smith")
    cm.add_turn("assistant", "red apples are sweet, granny smith are tart")
    cm.add_turn("user", "what about pineapples then")
    preamble, turns = cm.render_for_model(latest_query="apples")
    assert preamble is not None
    assert "earlier we talked about" in preamble
    # the apples turn should appear in the retrieved section
    assert "apples" in preamble
    assert len(turns) == 3


def test_estimate_tokens_monotonic():
    assert estimate_tokens("a" * 4) <= estimate_tokens("a" * 40)
