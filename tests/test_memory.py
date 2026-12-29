from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import Settings
from backend.core.agent_loop import AgentLoop
from backend.core.context_manager import ContextManager
from backend.core.prompt_manager import PromptManager
from backend.db.store import Store
from backend.memory.embedder import HashingEmbedder
from backend.memory.extractor import MemoryExtractor, parse_extraction
from backend.memory.manager import MemoryManager
from backend.obs.trace import TraceWriter
from backend.schemas import Message, ModelResult
from backend.tools.registry import ToolRegistry
from tests.fakes import FakeModelAdapter

CHAR = Path(__file__).resolve().parents[1] / "characters" / "presever.md"


def make_manager(extractor=None, **kw):
    store = Store(":memory:")
    emb = HashingEmbedder()
    params = dict(
        min_similarity=0.2,
        duplicate_sim=0.95,
        supersede_candidate_sim=0.3,
        supersede_rule_sim=0.4,
    )
    params.update(kw)
    mm = MemoryManager(store, emb, extractor=extractor, **params)
    return store, mm


async def test_apply_add_and_list():
    store, mm = make_manager()
    res = await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁", "importance": 0.6}])
    assert res[0]["action"] == "add"
    mems = store.list_memories()
    assert len(mems) == 1
    assert mems[0]["content"] == "用户喜欢喝拿铁"
    assert mems[0]["kind"] == "preference"


async def test_duplicate_is_skipped():
    store, mm = make_manager()
    c = [{"kind": "preference", "content": "用户喜欢喝拿铁"}]
    await mm.apply_candidates(c)
    res = await mm.apply_candidates(c)
    assert res[0]["action"] == "skip"
    assert len(store.list_memories()) == 1


async def test_supersede_closes_old_memory():
    store, mm = make_manager()
    await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁"}])
    res = await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁咖啡"}])
    assert res[0]["action"] == "supersede"
    active = store.list_memories()
    assert [m["content"] for m in active] == ["用户喜欢喝拿铁咖啡"]
    allm = store.list_memories(include_closed=True)
    closed = [m for m in allm if m["valid_to"] is not None]
    assert closed and closed[0]["content"] == "用户喜欢喝拿铁"


async def test_judge_supersede_yes():
    fake = FakeModelAdapter([[ModelResult(text="YES")]])
    store, mm = make_manager(extractor=MemoryExtractor(fake))
    await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁"}])
    res = await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁咖啡"}])
    assert res[0]["action"] == "supersede"


async def test_judge_supersede_no_keeps_both():
    fake = FakeModelAdapter([[ModelResult(text="NO")]])
    store, mm = make_manager(extractor=MemoryExtractor(fake))
    await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁"}])
    res = await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁咖啡"}])
    assert res[0]["action"] == "add"
    assert len(store.list_memories()) == 2


async def test_delete_hides_from_recall():
    store, mm = make_manager()
    res = await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁"}])
    mid = res[0]["id"]
    assert store.delete_memory(mid) is True
    assert store.list_memories() == []
    assert mm.recall("用户喜欢喝拿铁") == []


async def test_explicit_delete_op():
    store, mm = make_manager()
    res = await mm.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁"}])
    mid = res[0]["id"]
    res2 = await mm.apply_candidates([{"op": "delete", "target_id": mid}])
    assert res2[0]["action"] == "delete"
    assert store.list_memories() == []


def test_recall_min_similarity_filters_unrelated():
    store, mm = make_manager()
    content = "用户喜欢喝拿铁"
    store.add_memory(kind="preference", content=content, embedding=mm.embedder.encode([content])[0].tobytes())
    assert mm.recall("现在上海几点了") == []


def test_build_block_format():
    store, mm = make_manager()
    content = "用户喜欢喝拿铁"
    store.add_memory(kind="preference", content=content, embedding=mm.embedder.encode([content])[0].tobytes())
    block = mm.build_block("用户喜欢喝拿铁")
    assert "- [preference] 用户喜欢喝拿铁" in block


def test_parse_extraction_json_and_fence():
    assert parse_extraction("no json") == []
    assert parse_extraction('{"memories":[{"content":"x"}]}') == [{"content": "x"}]
    fenced = '好的，结果如下：\n```json\n{"memories":[{"kind":"profile","content":"用户叫小明"}]}\n```'
    assert parse_extraction(fenced)[0]["content"] == "用户叫小明"


async def test_extractor_with_fake_adapter():
    fenced = '```json\n{"memories":[{"kind":"profile","content":"用户叫小明","importance":0.7}]}\n```'
    fake = FakeModelAdapter([[ModelResult(text=fenced)]])
    ex = MemoryExtractor(fake)
    out = await ex.extract(user_text="我叫小明", assistant_text="好的")
    assert out[0]["content"] == "用户叫小明"
    assert fake.calls[0]["tools"] is None


async def test_remember_turn_stores_memory():
    fake = FakeModelAdapter(
        [[ModelResult(text='{"memories":[{"kind":"preference","content":"用户喜欢喝拿铁","importance":0.6}]}')]]
    )
    store, mm = make_manager(extractor=MemoryExtractor(fake))
    res = await mm.remember_turn(session_id="s1", user_text="我喜欢喝拿铁", assistant_text="好")
    assert res[0]["action"] == "add"
    assert store.list_memories()[0]["content"] == "用户喜欢喝拿铁"


async def test_agent_loop_injects_memory_and_extracts(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "t.db"),
        trace_dir=str(tmp_path / "traces"),
        character_path=str(CHAR),
    )
    store = Store(settings.db_path)
    emb = HashingEmbedder()
    seed = MemoryManager(store, emb, min_similarity=0.2)
    await seed.apply_candidates([{"kind": "preference", "content": "用户喜欢喝拿铁"}])

    main_fake = FakeModelAdapter([[ModelResult(text="你喜欢喝拿铁。", finish_reason="stop")]])
    ext_fake = FakeModelAdapter(
        [[ModelResult(text='{"memories":[{"kind":"event","content":"用户问起自己的喜好","importance":0.4}]}')]]
    )
    mm = MemoryManager(store, emb, extractor=MemoryExtractor(ext_fake), min_similarity=0.2)
    loop = AgentLoop(
        adapter=main_fake,
        registry=ToolRegistry(),
        prompt_manager=PromptManager(str(CHAR)),
        context_manager=ContextManager(settings.context_limit, settings.reserve_output_tokens),
        store=store,
        settings=settings,
        tracer=TraceWriter(settings.trace_dir),
        memory_manager=mm,
    )
    sid = store.create_session()
    events = [e async for e in loop.run(sid, "我喜欢喝什么？")]
    assert events[-1].kind == "turn_end"
    assert "用户喜欢喝拿铁" in main_fake.calls[0]["messages"][0].content
    contents = [m["content"] for m in store.list_memories()]
    assert "用户问起自己的喜好" in contents


async def test_agent_loop_uses_summary_and_skips_summarized_history(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "t.db"),
        trace_dir=str(tmp_path / "traces"),
        character_path=str(CHAR),
    )
    store = Store(settings.db_path)
    sid = store.create_session()
    id1 = store.add_message(sid, Message("user", "旧消息1"))
    store.add_message(sid, Message("assistant", "旧回复1"))
    store.add_message(sid, Message("user", "旧消息2"))
    store.set_summary(sid, "摘要XYZ：此前聊过旧消息", upto_message_id=id1 + 1)

    main_fake = FakeModelAdapter([[ModelResult(text="好", finish_reason="stop")]])
    loop = AgentLoop(
        adapter=main_fake,
        registry=ToolRegistry(),
        prompt_manager=PromptManager(str(CHAR)),
        context_manager=ContextManager(settings.context_limit, settings.reserve_output_tokens),
        store=store,
        settings=settings,
        tracer=TraceWriter(settings.trace_dir),
    )
    events = [e async for e in loop.run(sid, "继续")]
    assert events[-1].kind == "turn_end"
    msgs = main_fake.calls[0]["messages"]
    assert "摘要XYZ" in msgs[0].content
    assert any(m.content == "旧消息2" for m in msgs)
    assert not any(m.content == "旧消息1" for m in msgs)
