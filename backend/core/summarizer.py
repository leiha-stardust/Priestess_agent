from __future__ import annotations

from backend.schemas import Message, ModelResult

SUMMARY_SYSTEM = "你是对话摘要器。把给定的对话压缩成简洁要点，只输出摘要文本，不要解释。"

SUMMARY_PROMPT = """请把下面的对话压缩成摘要（不超过 200 字），保留：
- 用户的事实、偏好、目标、约定
- 未完成的事项与待办
- 不要编造，不要评价

{prev}[对话开始]
{transcript}
[对话结束]

摘要："""


class SessionSummarizer:
    """把同一会话里较早的消息压成摘要，ContextManager 之后只带摘要 + 最近若干条。"""

    def __init__(
        self,
        store,
        adapter,
        *,
        trigger_messages: int = 24,
        keep_recent: int = 8,
        min_new: int = 8,
        max_chars: int = 400,
    ):
        self.store = store
        self.adapter = adapter
        self.trigger_messages = trigger_messages
        self.keep_recent = keep_recent
        self.min_new = min_new
        self.max_chars = max_chars

    async def maybe_summarize(self, session_id: str) -> bool:
        msgs = self.store.list_messages(session_id)
        if len(msgs) < self.trigger_messages:
            return False
        prev, upto = self.store.get_summary(session_id)
        new_msgs = [m for m in msgs if (m.id or 0) > (upto or 0)]
        if len(new_msgs) <= self.keep_recent:
            return False
        to_sum = new_msgs[: -self.keep_recent]
        if len(to_sum) < self.min_new:
            return False

        transcript = self._render(to_sum)
        prev_block = f"[已有的更早摘要]\n{prev}\n\n" if prev else ""
        prompt = SUMMARY_PROMPT.format(prev=prev_block, transcript=transcript)

        text = ""
        try:
            async for ev in self.adapter.chat(
                [Message("system", SUMMARY_SYSTEM), Message("user", prompt)],
                tools=None,
                stream=False,
            ):
                if isinstance(ev, ModelResult):
                    text = ev.text
        except Exception:
            return False

        text = (text or "").strip()
        if not text:
            return False
        merged = (prev + "\n" + text).strip() if prev else text
        merged = merged[-self.max_chars :]
        self.store.set_summary(session_id, merged, upto_message_id=to_sum[-1].id)
        return True

    @staticmethod
    def _render(msgs: list[Message]) -> str:
        lines: list[str] = []
        for m in msgs:
            if m.role == "user":
                lines.append(f"用户：{m.content[:400]}")
            elif m.role == "assistant":
                if m.content:
                    lines.append(f"助手：{m.content[:400]}")
                if m.tool_calls:
                    names = ", ".join(
                        (tc.get("function") or {}).get("name", "?") for tc in m.tool_calls
                    )
                    lines.append(f"助手调用工具：{names}")
            elif m.role == "tool":
                lines.append(f"工具结果：{m.content[:300]}")
        return "\n".join(lines)
