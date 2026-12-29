"""W2 真模型冒烟：跨会话记忆召回 + 删除。需要 llama-server 在运行。"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.cli import build_runtime


async def say(loop, sid, text):
    print("\n=== 用户:", text)
    out = ""
    async for ev in loop.run(sid, text):
        if ev.kind == "text_delta":
            out += ev.data["text"]
            sys.stdout.write(ev.data["text"])
            sys.stdout.flush()
        elif ev.kind == "tool_call":
            print(f"\n  [tool] {ev.data['name']} {ev.data['arguments']}")
        elif ev.kind == "tool_result":
            print(f"  [result] {ev.data['content'][:200]}")
        elif ev.kind == "error":
            print(f"\n  [error] {ev.data['message']}")
        elif ev.kind == "turn_end":
            print(f"\n  (reason={ev.data['reason']} | {ev.data['elapsed_s']}s)")
    return out


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    settings, store, loop = build_runtime()
    s1 = store.create_session()
    print("session A:", s1)
    await say(loop, s1, "你好，我叫小明，是人工智能专业的大四学生。我喜欢喝拿铁。")
    print("\n--- 记忆（A 之后）---")
    for m in store.list_memories():
        print(f"  #{m['id']} [{m['kind']}] {m['content']}")
    await say(loop, s1, "我改喝美式了，不喝拿铁了。")
    print("\n--- 记忆（改口之后）---")
    for m in store.list_memories(include_closed=True):
        flag = "closed" if m["valid_to"] else "active"
        print(f"  #{m['id']} [{m['kind']}] ({flag}) {m['content']}")

    s2 = store.create_session()
    print("\nsession B:", s2)
    ans = await say(loop, s2, "我叫什么？我喜欢喝什么咖啡？")
    print("\n包含'小明':", "小明" in ans, "| 包含'美式':", "美式" in ans)

    print("\n--- 删除全部活跃记忆 ---")
    for m in store.list_memories():
        store.delete_memory(m["id"])
    s3 = store.create_session()
    print("session C:", s3)
    ans2 = await say(loop, s3, "我叫什么？我喜欢喝什么咖啡？")
    print("\n(删除后回答，应表示不知道):", ans2[:200])


if __name__ == "__main__":
    asyncio.run(main())
