"""长期记忆评测：python eval/run_memory_eval.py [--out docs/04-memory-eval-report.md]

注意：需要 llama-server 在运行（抽取用真实模型），需要 bge-small-zh-v1.5（首次会加载）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db.store import Store
from backend.llm.openai_compat import OpenAICompatAdapter
from backend.memory.embedder import BgeSmallZhEmbedder
from backend.memory.extractor import MemoryExtractor
from backend.memory.manager import MemoryManager


async def run_scenario(sc, base_url, embedder):
    store = Store(":memory:")
    adapter = OpenAICompatAdapter(base_url, "local", temperature=0.1, max_tokens=500)
    mm = MemoryManager(store, embedder, MemoryExtractor(adapter))

    for sess in sc["sessions"]:
        sid = store.create_session()
        for user_text, assistant_text in sess:
            await mm.remember_turn(session_id=sid, user_text=user_text, assistant_text=assistant_text)

    details = []
    for chk in sc["checks"]:
        t = chk["type"]
        if t == "active_contains":
            ok = any(chk["text"] in m["content"] for m in store.list_memories())
        elif t == "closed_contains":
            ok = any(
                chk["text"] in m["content"] and m["valid_to"]
                for m in store.list_memories(include_closed=True)
            )
        elif t == "recall_contains":
            hits = mm.recall(chk["query"])
            ok = any(chk["text"] in h.content for h in hits)
        elif t == "recall_empty":
            ok = len(mm.recall(chk["query"])) == 0
        else:
            ok = False
        details.append({"check": chk, "ok": ok})

    active = [m["content"] for m in store.list_memories()]
    closed = [m["content"] for m in store.list_memories(include_closed=True) if m["valid_to"]]
    return details, active, closed


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=str(Path(__file__).parent / "memory_scenarios.json"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default=str(ROOT / "docs" / "04-memory-eval-report.md"))
    args = ap.parse_args()

    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    embedder = BgeSmallZhEmbedder()

    rows = []
    passed = 0
    for sc in scenarios:
        details, active, closed = await run_scenario(sc, args.base_url, embedder)
        all_ok = all(d["ok"] for d in details)
        passed += int(all_ok)
        rows.append((sc, details, active, closed, all_ok))
        print(("PASS " if all_ok else "FAIL ") + sc["id"] + " [" + sc["ability"] + "]")
        for d in details:
            if not d["ok"]:
                print("   ✗", d["check"])
        print("   active:", " | ".join(active) or "（空）")
        if closed:
            print("   closed:", " | ".join(closed))

    lines = [
        "# 长期记忆评测报告（W2）",
        "",
        "场景数：%d，通过：%d" % (len(scenarios), passed),
        "",
        "| id | 能力 | 结果 | 活跃记忆 | 未通过检查 |",
        "|---|---|---|---|---|",
    ]
    for sc, details, active, closed, ok in rows:
        bad = "; ".join(json.dumps(d["check"], ensure_ascii=False) for d in details if not d["ok"]) or "-"
        lines.append(
            "| %s | %s | %s | %s | %s |"
            % (sc["id"], sc["ability"], "PASS" if ok else "FAIL", " / ".join(active) or "（空）", bad)
        )
    lines += ["", "> 生成方式：\`python eval/run_memory_eval.py\`（抽取器 = Qwen3.5-4B，temperature=0.1；embedding = bge-small-zh-v1.5）。"]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nreport ->", args.out)
    print("TOTAL %d/%d" % (passed, len(scenarios)))
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
