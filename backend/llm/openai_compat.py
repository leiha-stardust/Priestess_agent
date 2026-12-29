from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from backend.schemas import Message, ModelDelta, ModelEvent, ModelResult, ToolCallRequest


class OpenAICompatAdapter:
    """连接 llama-server 的 /v1/chat/completions（OpenAI 兼容协议）。"""

    def __init__(
        self,
        base_url: str,
        model: str = "local",
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def _payload(self, messages: list[Message], tools: list[dict] | None, stream: bool) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        *,
        stream: bool = True,
    ) -> AsyncIterator[ModelEvent]:
        payload = self._payload(messages, tools, stream)
        if stream:
            async for ev in self._chat_stream(payload):
                yield ev
        else:
            yield await self._chat_once(payload)

    async def _chat_stream(self, payload: dict) -> AsyncIterator[ModelEvent]:
        text_parts: list[str] = []
        calls: dict[int, dict] = {}
        finish = ""
        usage: dict[str, int] = {}

        timeout = httpx.Timeout(self.timeout_s, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "ignore")
                    raise RuntimeError(f"llama-server HTTP {resp.status_code}: {body[:500]}")
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        j = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if j.get("usage"):
                        usage = j["usage"]
                    choices = j.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        text_parts.append(delta["content"])
                        yield ModelDelta(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]

        tool_calls = [
            ToolCallRequest(
                id=s["id"] or f"call_{i}",
                name=s["name"],
                arguments=s["arguments"] or "{}",
            )
            for i, s in sorted(calls.items())
        ]
        yield ModelResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=finish,
            usage={k: int(v) for k, v in usage.items() if isinstance(v, (int, float))},
        )

    async def _chat_once(self, payload: dict) -> ModelResult:
        timeout = httpx.Timeout(self.timeout_s, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"llama-server HTTP {resp.status_code}: {resp.text[:500]}")
        j = resp.json()
        ch = j["choices"][0]
        msg = ch.get("message") or {}
        tool_calls = [
            ToolCallRequest(
                id=tc.get("id") or f"call_{i}",
                name=(tc.get("function") or {}).get("name", ""),
                arguments=(tc.get("function") or {}).get("arguments", "{}"),
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        usage = {k: int(v) for k, v in (j.get("usage") or {}).items() if isinstance(v, (int, float))}
        return ModelResult(
            text=msg.get("content") or "",
            tool_calls=tool_calls,
            finish_reason=ch.get("finish_reason") or "",
            usage=usage,
        )
