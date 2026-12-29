"""W1 真模型冒烟：经 AgentLoop 跑 4 轮对话（需要 llama-server 已在 8080 运行）。"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.cli import build_runtime


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    settings, store, loop = build_runtime()
    sid = store.create_session()
    print("session:", sid)

    turns = [
        "你好，你是谁？",
        "现在上海几点了？",
        "帮我把「明天下午三点交作业」记到备忘录里。",
        "我刚才让你记了什么？",
    ]
    for text in turns:
        print("\n=== 用户:", text)
        async for ev in loop.run(sid, text):
            if ev.kind == "text_delta":
                sys.stdout.write(ev.data["text"])
                sys.stdout.flush()
            elif ev.kind == "tool_call":
                print(f"\n  [tool] {ev.data['name']} {ev.data['arguments']}")
            elif ev.kind == "tool_result":
                tag = "ERROR" if ev.data.get("error") else "ok"
                print(f"  [result:{tag}] {ev.data['content'][:300]}")
            elif ev.kind == "error":
                print(f"\n  [error] {ev.data['message']}")
            elif ev.kind == "turn_end":
                d = ev.data
                print(f"\n  (reason={d['reason']} | in={d['tokens_in']} out={d['tokens_out']} | {d['elapsed_s']}s)")

    print("\ntrace file:", Path(settings.trace_dir) / f"{sid}.jsonl")
    print("db notes:", store.list_notes())


if __name__ == "__main__":
    asyncio.run(main())
