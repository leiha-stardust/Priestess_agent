"""命令行入口：python -m backend.cli [--session ID] [--new] [--no-memory]"""
from __future__ import annotations

import argparse
import asyncio
import sys

from backend.config import Settings, get_settings
from backend.core.agent_loop import AgentLoop
from backend.core.context_manager import ContextManager
from backend.core.prompt_manager import PromptManager
from backend.core.summarizer import SessionSummarizer
from backend.db.store import Store
from backend.llm.openai_compat import OpenAICompatAdapter
from backend.memory.embedder import BgeSmallZhEmbedder
from backend.memory.extractor import MemoryExtractor
from backend.memory.manager import MemoryManager
from backend.obs.trace import TraceWriter
from backend.rag.knowledge import KnowledgeBase
from backend.tools.builtin.notes import build_tools as build_note_tools
from backend.tools.builtin.time_tool import build_tool as build_time_tool
from backend.tools.registry import ToolRegistry


def build_runtime(settings: Settings | None = None, adapter=None, *, memory: bool = True):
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

    embedder = BgeSmallZhEmbedder()
    memory_manager = None
    summarizer = None
    if memory:
        # 抽取/摘要用低温度的独立适配器（同一个 llama-server）
        aux_adapter = OpenAICompatAdapter(
            settings.llama_base_url, settings.llama_model, temperature=0.1, max_tokens=500
        )
        memory_manager = MemoryManager(store, embedder, MemoryExtractor(aux_adapter))
        summarizer = SessionSummarizer(store, aux_adapter)

    knowledge_base = KnowledgeBase(store, embedder)
    if store.knowledge_stats()["chunks"] == 0:
        # 首次启动：把 knowledge/ 下的 markdown 建索引
        stats = knowledge_base.index_dir(settings.knowledge_dir)
        if stats["chunks"]:
            print(f"[kb] 已索引 {stats['docs']} 个文档 / {stats['chunks']} 个块")

    loop = AgentLoop(
        adapter=adapter,
        registry=registry,
        prompt_manager=PromptManager(settings.character_path),
        context_manager=ContextManager(settings.context_limit, settings.reserve_output_tokens),
        store=store,
        settings=settings,
        tracer=TraceWriter(settings.trace_dir),
        memory_manager=memory_manager,
        summarizer=summarizer,
        knowledge_base=knowledge_base,
    )
    return settings, store, loop


def _print_memories(store: Store) -> None:
    mems = store.list_memories()
    if not mems:
        print("（没有长期记忆）")
        return
    for m in mems:
        print(f"  #{m['id']} [{m['kind']}] {m['content']}  (imp={m['importance']}, at={m['created_at']})")


async def main_async(args) -> int:
    settings, store, loop = build_runtime(memory=not args.no_memory)
    sid = args.session or store.create_session()
    if not store.session_exists(sid):
        print(f"会话不存在: {sid}")
        return 1

    print(f"会话 {sid} | 模型服务 {settings.llama_base_url} | 输入 /exit 退出，/help 看命令")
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
            print("/exit 退出 | /memory 查看长期记忆 | /memory del <id> 删除一条 | /kb 知识库 | /kb reindex 重建索引")
            continue
        if text == "/kb":
            st = store.knowledge_stats()
            print(f"知识库：{st['docs']} 个文档 / {st['chunks']} 个块")
            for d in store.list_knowledge_docs():
                print(f"  - {d['doc_key']}  《{d['title']}》")
            continue
        if text == "/kb reindex":
            stats = KnowledgeBase(store, loop.knowledge_base.embedder).index_dir(settings.knowledge_dir) if loop.knowledge_base else None
            print(f"已重建索引：{stats}")
            continue
        if text == "/memory":
            _print_memories(store)
            continue
        if text.startswith("/memory del "):
            arg = text.split()[-1]
            ok = bool(arg.isdigit() and store.delete_memory(int(arg)))
            print("已删除" if ok else "未找到该记忆编号")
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
    parser = argparse.ArgumentParser(description="Preserver-Agent CLI (W2: memory)")
    parser.add_argument("--session", help="继续一个已有会话 id")
    parser.add_argument("--new", action="store_true", help="新建会话（默认行为）")
    parser.add_argument("--no-memory", action="store_true", help="关闭长期记忆（抽取/检索）")
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
