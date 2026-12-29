from __future__ import annotations

from backend.core.context_manager import ContextManager, estimate_tokens, truncate_text
from backend.schemas import Message


def test_estimate_tokens_positive():
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好") > estimate_tokens("hi")
    assert estimate_tokens("hello world") > 0


def test_truncate_text():
    text = "你好世界" * 100
    out = truncate_text(text, 20)
    assert out.endswith("…")
    assert len(out) < len(text)
    assert estimate_tokens(out) <= 30


def test_system_then_user():
    cm = ContextManager(total_limit=2000, reserve_output=200)
    msgs = cm.build(system="SYS", memory="", knowledge="", history=[], user_input="hi")
    assert [m.role for m in msgs] == ["system", "user"]
    assert msgs[0].content == "SYS"
    assert msgs[-1].content == "hi"


def test_memory_and_knowledge_are_injected_and_capped():
    cm = ContextManager(total_limit=2000, reserve_output=200, memory_cap=20, knowledge_cap=20)
    msgs = cm.build(system="SYS", memory="用户喜欢人工智能" * 50, knowledge="设定" * 100, history=[], user_input="hi")
    sys_text = msgs[0].content
    assert "关于用户" in sys_text and "角色知识库" in sys_text
    assert "…" in sys_text


def test_trims_old_turns_and_never_starts_with_orphan_tool():
    cm = ContextManager(total_limit=400, reserve_output=100)
    history: list[Message] = []
    for i in range(30):
        history.append(Message("user", f"问题{i} " + "内容" * 5))
        history.append(Message("assistant", f"回答{i} " + "内容" * 10))
    msgs = cm.build(system="SYS", memory="", knowledge="", history=history, user_input="现在的提问")
    assert msgs[0].role == "system"
    assert msgs[1].role == "user"
    assert msgs[-1].content == "现在的提问"
    assert all("问题0" not in m.content for m in msgs)


def test_tool_turn_kept_intact():
    cm = ContextManager(total_limit=3000, reserve_output=200)
    history = [
        Message("user", "现在几点"),
        Message(
            "assistant",
            "",
            tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}
            ],
        ),
        Message("tool", '{"datetime": "2026-01-01 10:00:00"}', tool_call_id="c1"),
        Message("assistant", "现在是十点。"),
    ]
    msgs = cm.build(system="SYS", memory="", knowledge="", history=history, user_input="谢谢")
    roles = [m.role for m in msgs]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert msgs[4].content == "现在是十点。"
