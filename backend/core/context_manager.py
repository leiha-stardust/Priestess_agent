from __future__ import annotations

import json

from backend.schemas import Message

_CJK_RANGES = (
    (0x2E80, 0x9FFF),   # CJK 及标点（含 3000-303F, 3400-4DBF, 4E00-9FFF）
    (0xF900, 0xFAFF),
    (0xFF00, 0xFFEF),   # 全角
)


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _CJK_RANGES)


def estimate_tokens(text: str) -> int:
    """粗估 token：CJK 字符≈1 token/字，其他≈4 字符/token，另加消息开销 4。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if _is_cjk(ch))
    other = len(text) - cjk
    return cjk + other // 4 + 4


def truncate_text(text: str, max_tokens: int) -> str:
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    out: list[str] = []
    used = 0
    for ch in text:
        cost = 1 if _is_cjk(ch) else 0.25
        if used + cost > max_tokens:
            break
        out.append(ch)
        used += cost
    return "".join(out).rstrip() + "…"


class ContextManager:
    def __init__(
        self,
        total_limit: int = 8192,
        reserve_output: int = 800,
        memory_cap: int = 300,
        knowledge_cap: int = 800,
        summary_cap: int = 400,
    ):
        self.total_limit = total_limit
        self.reserve_output = reserve_output
        self.memory_cap = memory_cap
        self.knowledge_cap = knowledge_cap
        self.summary_cap = summary_cap

    def build(
        self,
        *,
        system: str,
        memory: str,
        knowledge: str,
        history: list[Message],
        user_input: str,
        summary: str = "",
    ) -> list[Message]:
        budget = self.total_limit - self.reserve_output

        mem = truncate_text(memory, self.memory_cap) if memory else ""
        know = truncate_text(knowledge, self.knowledge_cap) if knowledge else ""
        summ = truncate_text(summary, self.summary_cap) if summary else ""

        system_text = system
        if summ:
            system_text += "\n\n【此前对话的摘要】\n" + summ
        if mem:
            system_text += "\n\n【关于用户 / 关系的长期记忆】\n" + mem
        if know:
            system_text += "\n\n【角色知识库】\n" + know

        sys_msg = Message("system", system_text)
        budget -= self._msg_tokens(sys_msg)
        budget -= estimate_tokens(user_input)

        turns = self._split_turns(history)
        kept: list[list[Message]] = []
        for turn in reversed(turns):
            cost = sum(self._msg_tokens(m) for m in turn)
            if cost <= budget:
                kept.append(turn)
                budget -= cost
            else:
                break
        kept.reverse()

        msgs: list[Message] = [sys_msg]
        for turn in kept:
            msgs.extend(turn)
        msgs.append(Message("user", user_input))
        return msgs

    @staticmethod
    def _msg_tokens(m: Message) -> int:
        n = estimate_tokens(m.content)
        if m.tool_calls:
            n += estimate_tokens(json.dumps(m.tool_calls, ensure_ascii=False))
        return n + 8

    @staticmethod
    def _split_turns(history: list[Message]) -> list[list[Message]]:
        """按 user 消息切成“轮”；第一轮 user 之前的内容归到第一个伪轮。"""
        turns: list[list[Message]] = []
        current: list[Message] = []
        for m in history:
            if m.role == "user":
                if current:
                    turns.append(current)
                current = [m]
            else:
                if not current and not turns:
                    current = []
                current.append(m)
        if current:
            turns.append(current)
        return turns
