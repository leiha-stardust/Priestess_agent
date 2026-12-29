from __future__ import annotations

from typing import AsyncIterator

from backend.schemas import ModelEvent


class FakeModelAdapter:
    """按脚本回放模型事件；记录每次收到的 messages / tools。脚本用完就报错。"""

    def __init__(self, script: list[list[ModelEvent]]):
        self.script = list(script)
        self.calls: list[dict] = []

    async def chat(self, messages, tools=None, *, stream=True) -> AsyncIterator[ModelEvent]:
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self.script:
            raise AssertionError("FakeModelAdapter 脚本用完了")
        for ev in self.script.pop(0):
            yield ev
