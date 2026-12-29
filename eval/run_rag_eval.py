"""角色知识库 RAG 评测：python eval/run_rag_eval.py

不需要 llama-server（只用 bge embedding + BM25）；首次会加载 bge-small-zh-v1.5。
产出：docs/rag-eval-report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db.store import Store
from backend.memory.embedder import BgeSmallZhEmbedder
from backend.rag.knowledge import KnowledgeBase

KS = (1, 3, 5)


def evaluate_hybrid(kb: KnowledgeBase, scenarios: list[dict]):
    rows = []
    for sc in scenarios:
        hits = kb.search(sc["question"], top_k=max(KS))
        rank = None
        for i, h in enumerate(hits, 1):
            blob = (h.heading or "") + "\n" + (h.text or "")
            if any(e in blob for e in sc["expect"]):
                rank = i
                break
        rows.append({"id": sc["id"], "question": sc["question"], "rank": rank,
                     "top": hits[0].text[:80] if hits else ""})
    return rows


def evaluate_dense_only(store: Store, embedder: BgeSmallZhEmbedder, scenarios: list[dict]):
    chunks = store.list_knowledge_chunks()
    rows = []
    for sc in scenarios:
        qv = embedder.encode([sc["question"]])[0]
        scored = []
        for c in chunks:
            mv = np.frombuffer(c["embedding"], dtype="float32")
            scored.append((float(mv @ qv), c))
        scored.sort(key=lambda x: -x[0])
        rank = None
        for i, (_, c) in enumerate(scored, 1):
            blob = (c["heading"] or "") + "\n" + (c["text"] or "")
            if any(e in blob for e in sc["expect"]):
                rank = i
                break
        rows.append(rank)
    return rows


def summarize(ranks):
    n = len(ranks)
    out = {}
    for k in KS:
        out["recall@%d" % k] = sum(1 for r in ranks if r is not None and r <= k) / n
    mrr = sum((1.0 / r) for r in ranks if r) / n
    out["MRR"] = mrr
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=str(Path(__file__).parent / "knowledge_scenarios.json"))
    ap.add_argument("--knowledge", default=str(ROOT / "knowledge"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "rag-eval-report.md"))
    args = ap.parse_args()

    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    embedder = BgeSmallZhEmbedder()
    store = Store(":memory:")
    kb = KnowledgeBase(store, embedder)
    stats = kb.index_dir(args.knowledge)
    print("indexed:", stats)

    hybrid_rows = evaluate_hybrid(kb, scenarios)
    hybrid_ranks = [r["rank"] for r in hybrid_rows]
    dense_ranks = evaluate_dense_only(store, embedder, scenarios)
    h_sum = summarize(hybrid_ranks)
    d_sum = summarize(dense_ranks)

    for r in hybrid_rows:
        print(("rank=%s " % r["rank"]) + r["id"] + " " + r["question"])
    print("hybrid:", {k: round(v, 3) for k, v in h_sum.items()})
    print("dense-only:", {k: round(v, 3) for k, v in d_sum.items()})

    lines = [
        "# RAG 评测报告（W3）",
        "",
        "- 语料：knowledge/，%d 个文档 / %d 个块" % (stats["docs"], stats["chunks"]),
        "- 题量：%d（expect 子串命中判定）" % len(scenarios),
        "- 检索：bge-small-zh-v1.5 余弦 + 字符 bigram BM25 → RRF(k=60, 等权)；top_k=5",
        "",
        "| 检索方式 | recall@1 | recall@3 | recall@5 | MRR |",
        "|---|---|---|---|---|",
        "| 混合（dense+BM25+RRF） | %.2f | %.2f | %.2f | %.3f |"
        % (h_sum["recall@1"], h_sum["recall@3"], h_sum["recall@5"], h_sum["MRR"]),
        "| 仅向量（dense） | %.2f | %.2f | %.2f | %.3f |"
        % (d_sum["recall@1"], d_sum["recall@3"], d_sum["recall@5"], d_sum["MRR"]),
        "",
        "| id | 问题 | 命中排名 | top1 片段 |",
        "|---|---|---|---|",
    ]
    for r in hybrid_rows:
        lines.append("| %s | %s | %s | %s |" % (r["id"], r["question"], r["rank"], r["top"].replace("|", " ").replace("\n", " ")))
    lines += ["", "> 生成方式：\`python eval/run_rag_eval.py\`"]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("report ->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
