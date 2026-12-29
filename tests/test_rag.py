from __future__ import annotations

from pathlib import Path

from backend.config import Settings
from backend.core.agent_loop import AgentLoop
from backend.core.context_manager import ContextManager
from backend.core.prompt_manager import PromptManager
from backend.db.store import Store
from backend.memory.embedder import HashingEmbedder
from backend.obs.trace import TraceWriter
from backend.rag.chunker import split_markdown
from backend.rag.knowledge import KnowledgeBase, char_ngrams
from backend.schemas import ModelResult
from backend.tools.registry import ToolRegistry
from tests.fakes import FakeModelAdapter

CHAR = Path(__file__).resolve().parents[1] / "characters" / "presever.md"


def make_kb():
    store = Store(":memory:")
    kb = KnowledgeBase(store, HashingEmbedder())
    return store, kb


def test_split_markdown_headings():
    text = "# 标题A\n内容A\n## 小节B\n内容B\n"
    chunks = split_markdown(text)
    assert [c.heading for c in chunks] == ["标题A", "小节B"]
    assert chunks[0].text == "内容A"


def test_split_markdown_long_body():
    body = "。".join(["这是一句用来测试分块的句子"] * 40) + "。"
    chunks = split_markdown("# T\n" + body, max_chars=100)
    assert len(chunks) > 3
    assert all(len(c.text) <= 100 for c in chunks)


def test_char_ngrams():
    assert char_ngrams("你好世界") == ["你好", "好世", "世界"]
    assert char_ngrams("") == []


def test_index_and_search():
    store, kb = make_kb()
    kb.index_text("doc1", "称呼约定", "# 称呼约定\n普瑞赛斯固定称呼用户为预言家。\n## 自称\n她自称普瑞赛斯。")
    hits = kb.search("普瑞赛斯怎么称呼用户")
    assert hits
    assert any("预言家" in h.text for h in hits[:2])
    assert hits[0].rrf > 0
    assert hits[0].dense_sim is not None


def test_index_empty_is_noop():
    store, kb = make_kb()
    assert kb.index_text("doc1", "空", "") == 0
    assert kb.search("任何问题") == []


def test_index_dir_and_stats(tmp_path):
    (tmp_path / "a.md").write_text("# 文档A\n## 小节\n甲内容甲内容\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# 文档B\n乙内容\n", encoding="utf-8")
    store, kb = make_kb()
    stats = kb.index_dir(tmp_path)
    assert stats == {"docs": 2, "chunks": 2}
    assert store.knowledge_stats() == {"docs": 2, "chunks": 2}


def test_reindex_replaces_chunks():
    store, kb = make_kb()
    kb.index_text("doc1", "标题", "# 标题\n旧内容旧内容")
    kb.index_text("doc1", "标题", "# 标题\n新内容新内容")
    chunks = store.list_knowledge_chunks()
    assert len(chunks) == 1
    assert "新内容" in chunks[0]["text"]


def test_build_block_format():
    store, kb = make_kb()
    kb.index_text("doc1", "称呼约定", "# 称呼约定\n普瑞赛斯固定称呼用户为预言家。")
    block = kb.build_block("普瑞赛斯怎么称呼用户")
    assert "[1] 称呼约定" in block
    assert "预言家" in block


def test_build_block_empty_when_no_match():
    store, kb = make_kb()
    kb.index_text("doc1", "称呼约定", "# 称呼约定\n普瑞赛斯固定称呼用户为预言家。")
    assert kb.build_block("") == ""


async def test_agent_loop_injects_knowledge(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "t.db"),
        trace_dir=str(tmp_path / "traces"),
        character_path=str(CHAR),
    )
    store = Store(settings.db_path)
    kb = KnowledgeBase(store, HashingEmbedder())
    kb.index_text("doc1", "称呼约定", "# 称呼约定\n普瑞赛斯固定称呼用户为预言家。")

    fake = FakeModelAdapter([[ModelResult(text="我称呼你为预言家。", finish_reason="stop")]])
    loop = AgentLoop(
        adapter=fake,
        registry=ToolRegistry(),
        prompt_manager=PromptManager(str(CHAR)),
        context_manager=ContextManager(settings.context_limit, settings.reserve_output_tokens),
        store=store,
        settings=settings,
        tracer=TraceWriter(settings.trace_dir),
        knowledge_base=kb,
    )
    sid = store.create_session()
    events = [e async for e in loop.run(sid, "普瑞赛斯怎么称呼用户？")]
    assert events[-1].kind == "turn_end"
    sys_text = fake.calls[0]["messages"][0].content
    assert "角色知识库" in sys_text
    assert "普瑞赛斯固定称呼用户为预言家" in sys_text
