from __future__ import annotations

from pathlib import Path

from backend.config import Settings
from backend.core.agent_loop import AgentLoop
from backend.core.context_manager import ContextManager
from backend.core.prompt_manager import PromptManager
from backend.db.store import Store
from backend.obs.trace import TraceWriter
from backend.schemas import ModelDelta, ModelResult, ToolCallRequest
from backend.tools.registry import ToolRegistry, ToolSpec
from tests.fakes import FakeModelAdapter

CHAR = Path(__file__).resolve().parents[1] / "characters" / "presever.md"


async def _ping(args: dict) -> str:
    return f"pong:{args['x']}"


def make_env(tmp_path, script, *, max_steps=6, turn_timeout_s=60.0, extra_tools=None):
    settings = Settings(
        db_path=str(tmp_path / "t.db"),
        trace_dir=str(tmp_path / "traces"),
        character_path=str(CHAR),
        max_steps=max_steps,
        turn_timeout_s=turn_timeout_s,
    )
    store = Store(settings.db_path)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="ping",
            description="测试工具 ping",
            parameters={
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
                "additionalProperties": False,
            },
            handler=_ping,
        )
    )
    for t in extra_tools or []:
        registry.register(t)
    adapter = FakeModelAdapter(script)
    loop = AgentLoop(
        adapter=adapter,
        registry=registry,
        prompt_manager=PromptManager(settings.character_path),
        context_manager=ContextManager(settings.context_limit, settings.reserve_output_tokens),
        store=store,
        settings=settings,
        tracer=TraceWriter(settings.trace_dir),
    )
    return loop, store, adapter


async def collect(loop, sid, text):
    return [e async for e in loop.run(sid, text)]


async def test_simple_answer(tmp_path):
    script = [
        [ModelDelta("你好，"), ModelDelta("预言家"), ModelResult(text="你好，预言家", finish_reason="stop")]
    ]
    loop, store, adapter = make_env(tmp_path, script)
    sid = store.create_session()
    events = await collect(loop, sid, "你好")
    assert [e.kind for e in events] == ["text_delta", "text_delta", "turn_end"]
    assert events[-1].data["reason"] == "stop"
    msgs = store.list_messages(sid)
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].content == "你好，预言家"
    assert "预言家" in adapter.calls[0]["messages"][0].content


async def test_tool_call_roundtrip(tmp_path):
    script = [
        [ModelResult(tool_calls=[ToolCallRequest(id="c1", name="ping", arguments='{"x":"hi"}')], finish_reason="tool_calls")],
        [ModelDelta("好"), ModelResult(text="好", finish_reason="stop")],
    ]
    loop, store, adapter = make_env(tmp_path, script)
    sid = store.create_session()
    events = await collect(loop, sid, "ping 一下")
    kinds = [e.kind for e in events]
    assert "tool_call" in kinds and "tool_result" in kinds
    tr = [e for e in events if e.kind == "tool_result"][0]
    assert tr.data["error"] is False
    assert tr.data["content"] == "pong:hi"

    msgs = store.list_messages(sid)
    assert [m.role for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert msgs[1].tool_calls[0]["function"]["name"] == "ping"
    assert msgs[2].tool_call_id == "c1"

    second_call = adapter.calls[1]["messages"]
    assert second_call[-1].role == "tool"
    assert second_call[-1].tool_call_id == "c1"

    assert (tmp_path / "traces" / f"{sid}.jsonl").exists()
    assert len(store.list_traces(sid)) >= 2


async def test_unknown_tool_is_error_text(tmp_path):
    script = [
        [ModelResult(tool_calls=[ToolCallRequest(id="c1", name="nope", arguments="{}")], finish_reason="tool_calls")],
        [ModelResult(text="好的", finish_reason="stop")],
    ]
    loop, store, _ = make_env(tmp_path, script)
    sid = store.create_session()
    events = await collect(loop, sid, "调用不存在的工具")
    tr = [e for e in events if e.kind == "tool_result"][0]
    assert tr.data["error"] is True
    assert "未知工具" in tr.data["content"]


async def test_invalid_arguments_is_error_text(tmp_path):
    script = [
        [ModelResult(tool_calls=[ToolCallRequest(id="c1", name="ping", arguments='{"y":1}')], finish_reason="tool_calls")],
        [ModelResult(text="好的", finish_reason="stop")],
    ]
    loop, store, _ = make_env(tmp_path, script)
    sid = store.create_session()
    events = await collect(loop, sid, "错误参数")
    tr = [e for e in events if e.kind == "tool_result"][0]
    assert tr.data["error"] is True
    assert "校验失败" in tr.data["content"]


async def test_max_steps(tmp_path):
    script = [
        [ModelResult(tool_calls=[ToolCallRequest(id=f"c{i}", name="ping", arguments='{"x":"%d"}' % i)], finish_reason="tool_calls")]
        for i in range(3)
    ]
    loop, store, adapter = make_env(tmp_path, script, max_steps=3)
    sid = store.create_session()
    events = await collect(loop, sid, "一直调工具")
    assert len(adapter.calls) == 3
    assert events[-1].kind == "turn_end"
    assert events[-1].data["reason"] == "max_steps"


async def test_duplicate_call_stops(tmp_path):
    script = [
        [ModelResult(tool_calls=[ToolCallRequest(id="c1", name="ping", arguments='{"x":"a"}')], finish_reason="tool_calls")],
        [ModelResult(tool_calls=[ToolCallRequest(id="c2", name="ping", arguments='{"x":"a"}')], finish_reason="tool_calls")],
        [ModelResult(text="不应该走到这里", finish_reason="stop")],
    ]
    loop, store, adapter = make_env(tmp_path, script)
    sid = store.create_session()
    events = await collect(loop, sid, "重复调用")
    assert len(adapter.calls) == 2
    assert events[-1].data["reason"] == "duplicate_call"
    assert any(e.kind == "error" for e in events)


async def test_permission_deny(tmp_path):
    def spec_deny():
        return ToolSpec(
            name="danger",
            description="deny 工具",
            parameters={"type": "object", "properties": {}},
            handler=_ping,
            permission="deny",
        )

    script = [
        [ModelResult(tool_calls=[ToolCallRequest(id="c1", name="danger", arguments="{}")], finish_reason="tool_calls")],
        [ModelResult(text="好的", finish_reason="stop")],
    ]
    loop, store, _ = make_env(tmp_path, script, extra_tools=[spec_deny()])
    sid = store.create_session()
    events = await collect(loop, sid, "调危险工具")
    tr = [e for e in events if e.kind == "tool_result"][0]
    assert tr.data["error"] is True and "拒绝" in tr.data["content"]


async def test_turn_timeout(tmp_path):
    script = [[ModelResult(text="不会用到", finish_reason="stop")]]
    loop, store, adapter = make_env(tmp_path, script, turn_timeout_s=0.0)
    sid = store.create_session()
    events = await collect(loop, sid, "超时")
    assert len(adapter.calls) == 0
    assert events[-1].data["reason"] == "timeout"
    assert any(e.kind == "error" for e in events)
