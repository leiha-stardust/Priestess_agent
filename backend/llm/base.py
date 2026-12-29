from __future__ import annotations

from typing import AsyncIterator, Protocol

from backend.schemas import Message, ModelEvent


class ModelAdapter(Protocol):
    def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        *,
        stream: bool = True,
    ) -> AsyncIterator[ModelEvent]: ...
