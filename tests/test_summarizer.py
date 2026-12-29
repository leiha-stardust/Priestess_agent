from __future__ import annotations

from backend.core.context_manager import ContextManager
from backend.core.summarizer import SessionSummarizer
from backend.db.store import Store
from backend.schemas import Message, ModelResult
from tests.fakes import FakeModelAdapter


async def test_summarizer_noop_when_short():
    store = Store(":memory:")
    sid = store.create_session()
    for i in range(5):
        store.add_message(sid, Message("user", f"q{i}"))
    fake = FakeModelAdapter([])
    sm = SessionSummarizer(store, fake)
    assert await sm.maybe_summarize(sid) is False


async def test_summarizer_creates_summary_and_keeps_recent():
    store = Store(":memory:")
    sid = store.create_session()
    for i in range(30):
        store.add_message(sid, Message("user", f"问题{i}"))
        store.add_message(sid, Message("assistant", f"回答{i}"))
    fake = FakeModelAdapter([[ModelResult(text="用户问了 0 到 21 号问题。")]])
    sm = SessionSummarizer(store, fake, trigger_messages=24, keep_recent=8, min_new=8)
    assert await sm.maybe_summarize(sid) is True
    content, upto = store.get_summary(sid)
    assert content == "用户问了 0 到 21 号问题。"
    assert upto is not None
    rest = store.list_messages(sid, after_id=upto)
    assert len(rest) == 8
    assert "问题0" in fake.calls[0]["messages"][1].content


def test_context_manager_injects_summary():
    cm = ContextManager(total_limit=2000, reserve_output=200)
    msgs = cm.build(
        system="SYS", memory="", knowledge="", history=[], user_input="hi", summary="用户之前问过时间。"
    )
    assert "此前对话的摘要" in msgs[0].content
    assert "用户之前问过时间" in msgs[0].content
