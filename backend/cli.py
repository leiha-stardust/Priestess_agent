"""W1 命令行入口：python -m backend.cli [--session ID] [--new]"""
from __future__ import annotations

import argparse
import asyncio
import sys

from backend.config import Settings, get_settings
from backend.core.agent_loop import AgentLoop
from backend.core.context_manager import ContextManager
from backend.core.prompt_manager import PromptManager
from backend.db.store import Store
from backend.llm.openai_compat import OpenAICompatAdapter
from backend.obs.trace import TraceWriter
from backend.tools.builtin.notes import build_tools as build_note_tools
from backend.tools.builtin.time_tool import build_tool as build_time_tool
from backend.tools.registry import ToolRegistry


def build_runtime(settings: Settings | None = None, adapter=None):
    settings = settings or get_settings()
    store = Store(settings.db_path)
    adapter = adapter or OpenAICompatAdapter(
        settings.llama_base_url,
        settings.llama_model,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens_per_turn,
    )
    registry = ToolRegistry()
    registry.register(build_time_tool(settings.default_tool_timeout_s))
    for spec in build_note_tools(store, settings.default_tool_timeout_s):
        registry.register(spec)

    loop = AgentLoop(
        adapter=adapter,
        registry=registry,
        prompt_manager=PromptManager(settings.character_path),
        context_manager=ContextManager(settings.context_limit, settings.reserve_output_tokens),
        store=store,
        settings=settings,
        tracer=TraceWriter(settings.trace_dir),
    )
    return settings, store, loop


async def main_async(args) -> int:
    settings, store, loop = build_runtime()
    sid = args.session or store.create_session()
    if not store.session_exists(sid):
        print(f"会话不存在: {sid}")
        return 1

    print(f"会话 {sid} | 模型服务 {settings.llama_base_url} | 输入 /exit 退出")
    while True:
        try:
            user_input = await asyncio.to_thread(input, "\n你> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        text = user_input.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        if text == "/help":
            print("/exit 退出；其余文字发给你正在对话的角色")
            continue

        async for ev in loop.run(sid, text):
            if ev.kind == "text_delta":
                sys.stdout.write(ev.data["text"])
                sys.stdout.flush()
            elif ev.kind == "tool_call":
                print(f"\n  [tool] {ev.data['name']} {ev.data['arguments']}")
            elif ev.kind == "tool_result":
                tag = "ERROR" if ev.data.get("error") else "ok"
                print(f"  [result:{tag}] {ev.data['content']}")
            elif ev.kind == "error":
                print(f"\n  [error] {ev.data['message']}")
            elif ev.kind == "turn_end":
                d = ev.data
                print(
                    f"\n  (结束: {d['reason']} | in {d['tokens_in']} / out {d['tokens_out']} tok | {d['elapsed_s']}s)"
                )
    print(f"会话已保存: {sid}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Preserver-Agent CLI (W1)")
    parser.add_argument("--session", help="继续一个已有会话 id")
    parser.add_argument("--new", action="store_true", help="新建会话（默认行为）")
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
