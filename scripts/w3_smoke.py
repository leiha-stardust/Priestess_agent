"""W3 真模型冒烟：知识库注入对话。需要 llama-server 在运行。"""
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
    settings, store, loop = build_runtime(memory=False)
    if loop.knowledge_base is not None and store.knowledge_stats()["chunks"] == 0:
        print("index:", loop.knowledge_base.index_dir(settings.knowledge_dir))
    print("kb stats:", store.knowledge_stats())
    sid = store.create_session()
    q1 = "知识库和模型记忆冲突时以哪个为准？"
    print("retrieved block for q1:\n", loop.knowledge_base.build_block(q1))
    ans1 = await say(loop, sid, q1)
    print("\n包含'知识库':", "知识库" in ans1)

    q2 = "普瑞赛斯会叫用户「主人」吗？"
    print("\nretrieved block for q2:\n", loop.knowledge_base.build_block(q2))
    ans2 = await say(loop, sid, q2)
    print("\n包含'主人':", "主人" in ans2)


if __name__ == "__main__":
    asyncio.run(main())
