from __future__ import annotations

import json
import time
from typing import AsyncIterator

from backend.schemas import (
    AgentEvent,
    Message,
    ModelDelta,
    ModelResult,
    ToolCallRequest,
)


class AgentLoop:
    def __init__(
        self,
        *,
        adapter,
        registry,
        prompt_manager,
        context_manager,
        store,
        settings,
        tracer=None,
        memory_manager=None,
        summarizer=None,
        knowledge_base=None,
    ):
        self.adapter = adapter
        self.registry = registry
        self.prompt_manager = prompt_manager
        self.context_manager = context_manager
        self.store = store
        self.settings = settings
        self.tracer = tracer
        self.memory_manager = memory_manager
        self.summarizer = summarizer
        self.knowledge_base = knowledge_base

    async def run(self, session_id: str, user_input: str) -> AsyncIterator[AgentEvent]:
        t0 = time.monotonic()
        deadline = t0 + self.settings.turn_timeout_s

        summary_text, upto_id = self.store.get_summary(session_id)
        history = self.store.list_messages(session_id, after_id=upto_id)
        memory_block = ""
        if self.memory_manager is not None:
            try:
                memory_block = self.memory_manager.build_block(user_input)
            except Exception:
                memory_block = ""
        knowledge_block = ""
        if self.knowledge_base is not None:
            try:
                knowledge_block = self.knowledge_base.build_block(user_input)
            except Exception:
                knowledge_block = ""
        context = self.context_manager.build(
            system=self.prompt_manager.system_prompt(),
            memory=memory_block,
            knowledge=knowledge_block,
            history=history,
            user_input=user_input,
            summary=summary_text,
        )
        user_msg_id = self.store.add_message(session_id, Message("user", user_input))
        messages: list[Message] = list(context)

        usage_in = 0
        usage_out = 0
        seen_calls: set[tuple[str, str]] = set()
        finished_reason = "max_steps"
        final_text = ""

        for step in range(1, self.settings.max_steps + 1):
            if time.monotonic() >= deadline:
                yield AgentEvent("error", {"message": "回合超时，已终止"})
                finished_reason = "timeout"
                break

            step_t0 = time.monotonic()
            result: ModelResult | None = None
            try:
                async for ev in self.adapter.chat(messages, tools=self.registry.specs() or None):
                    if isinstance(ev, ModelDelta):
                        yield AgentEvent("text_delta", {"text": ev.text})
                    elif isinstance(ev, ModelResult):
                        result = ev
            except Exception as e:
                yield AgentEvent("error", {"message": f"模型调用失败: {type(e).__name__}: {e}"})
                finished_reason = "model_error"
                break

            if result is None:
                yield AgentEvent("error", {"message": "模型没有返回结果"})
                finished_reason = "model_error"
                break

            usage = result.usage or {}
            if usage.get("prompt_tokens"):
                usage_in = int(usage["prompt_tokens"])
            if usage.get("completion_tokens"):
                usage_out += int(usage["completion_tokens"])

            latency_ms = (time.monotonic() - step_t0) * 1000
            self._trace(
                session_id,
                step,
                "model_call",
                {
                    "model_text": result.text,
                    "tool_calls": [
                        {"id": c.id, "name": c.name, "arguments": c.arguments}
                        for c in result.tool_calls
                    ],
                    "finish_reason": result.finish_reason,
                    "n_messages": len(messages),
                },
                latency_ms,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )

            if not result.tool_calls:
                self.store.add_message(session_id, Message("assistant", result.text))
                finished_reason = result.finish_reason or "stop"
                final_text = result.text
                break

            assistant_msg = Message(
                "assistant",
                result.text,
                tool_calls=[
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in result.tool_calls
                ],
            )
            self.store.add_message(session_id, assistant_msg)
            messages.append(assistant_msg)

            stop_turn = False
            for call in result.tool_calls:
                yield AgentEvent(
                    "tool_call",
                    {"id": call.id, "name": call.name, "arguments": call.arguments},
                )
                key = (call.name, self._norm_args(call.arguments))
                if key in seen_calls:
                    content = "检测到重复的工具调用（同名同参），已停止本次回合。"
                    self._append_tool(messages, session_id, call, content)
                    yield AgentEvent(
                        "tool_result",
                        {"id": call.id, "name": call.name, "content": content, "error": True},
                    )
                    yield AgentEvent("error", {"message": "检测到重复调用，回合终止"})
                    finished_reason = "duplicate_call"
                    stop_turn = True
                    break
                seen_calls.add(key)

                call_t0 = time.monotonic()
                content, is_error = await self.registry.call(call)
                self._append_tool(messages, session_id, call, content)
                yield AgentEvent(
                    "tool_result",
                    {"id": call.id, "name": call.name, "content": content, "error": is_error},
                )
                self._trace(
                    session_id,
                    step,
                    "tool_call",
                    {"name": call.name, "arguments": call.arguments, "error": is_error, "result": content},
                    (time.monotonic() - call_t0) * 1000,
                )

            if stop_turn:
                break

        if finished_reason == "stop" and final_text:
            if self.memory_manager is not None:
                try:
                    await self.memory_manager.remember_turn(
                        session_id=session_id,
                        user_text=user_input,
                        assistant_text=final_text,
                        source_message_id=user_msg_id,
                    )
                except Exception:
                    pass
            if self.summarizer is not None:
                try:
                    await self.summarizer.maybe_summarize(session_id)
                except Exception:
                    pass

        yield AgentEvent(
            "turn_end",
            {
                "reason": finished_reason,
                "tokens_in": usage_in,
                "tokens_out": usage_out,
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
        )

    # ---------- helpers ----------
    def _append_tool(self, messages: list[Message], session_id: str, call: ToolCallRequest, content: str) -> None:
        msg = Message("tool", content, tool_call_id=call.id)
        messages.append(msg)
        self.store.add_message(session_id, msg)

    @staticmethod
    def _norm_args(raw: str) -> str:
        try:
            return json.dumps(json.loads(raw), sort_keys=True, ensure_ascii=False)
        except Exception:
            return raw or ""

    def _trace(
        self,
        session_id: str,
        step: int,
        kind: str,
        payload: dict,
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        try:
            self.store.add_trace(session_id, step, kind, payload, latency_ms, tokens_in, tokens_out)
        except Exception:
            pass
        if self.tracer is not None:
            try:
                self.tracer.write(session_id, step, kind, payload, latency_ms)
            except Exception:
                pass
