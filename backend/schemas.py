from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    id: int | None = None

    def to_openai(self) -> dict:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        return d


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: str


@dataclass
class ModelDelta:
    text: str


@dataclass
class ModelResult:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)


ModelEvent = ModelDelta | ModelResult


@dataclass
class AgentEvent:
    kind: Literal["text_delta", "tool_call", "tool_result", "turn_end", "error"]
    data: dict[str, Any] = field(default_factory=dict)
