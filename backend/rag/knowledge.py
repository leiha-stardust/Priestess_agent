from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.core.context_manager import truncate_text
from backend.rag.chunker import split_markdown

_PUNCT = re.compile(r"[\s，。、；：？！,.;:?!\"'“”‘’()（）\[\]【】《》<>·\-—_]+")


def char_ngrams(text: str, n: int = 2) -> list[str]:
    """中文字符 n-gram：中文没有空格分词，用 bigram 当词项（BM25 用）。"""
    t = _PUNCT.sub("", text or "")
    if len(t) < n:
        return [t] if t else []
    return [t[i : i + n] for i in range(len(t) - n + 1)]


@dataclass
class RagHit:
    chunk_id: int
    doc_id: int
    doc_key: str
    title: str
    heading: str
    text: str
    dense_sim: float
    dense_rank: int | None
    lex_rank: int | None
    rrf: float


class KnowledgeBase:
    """角色知识库 RAG：Markdown → 分块 → bge 向量 + 字符 bigram BM25 → RRF → 注入块。"""

    def __init__(
        self,
        store,
        embedder,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
        w_dense: float = 1.0,
        w_lex: float = 1.0,
        token_cap: int = 800,
        max_chunk_chars: int = 450,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.w_dense = w_dense
        self.w_lex = w_lex
        self.token_cap = token_cap
        self.max_chunk_chars = max_chunk_chars
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

    # ---------- indexing ----------
    def index_text(self, doc_key: str, title: str, text: str, source: str | None = None) -> int:
        doc_id = self.store.upsert_knowledge_doc(doc_key, title, source)
        chunks = split_markdown(text, max_chars=self.max_chunk_chars)
        if not chunks:
            return 0
        embed_texts = [f"{c.heading}\n{c.text}" if c.heading else c.text for c in chunks]
        vecs = self.embedder.encode(embed_texts)
        for i, (c, v) in enumerate(zip(chunks, vecs)):
            self.store.add_knowledge_chunk(doc_id, i, c.heading, c.text, v.astype("float32").tobytes())
        return len(chunks)

    def index_dir(self, directory: str | Path) -> dict:
        d = Path(directory)
        if not d.exists():
            return {"docs": 0, "chunks": 0}
        self.store.clear_knowledge()
        n_docs = 0
        n_chunks = 0
        for p in sorted(d.glob("*.md")):
            if p.name.lower().startswith("readme"):
                continue  # 说明文件不进语料
            text = p.read_text(encoding="utf-8")
            title = self._title_of(text, p.stem)
            n = self.index_text(str(p.name), title, text, source=str(p.name))
            if n:
                n_docs += 1
                n_chunks += n
        return {"docs": n_docs, "chunks": n_chunks}

    @staticmethod
    def _title_of(text: str, fallback: str) -> str:
        for line in text.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return fallback

    # ---------- retrieval ----------
    def search(self, query: str, top_k: int | None = None) -> list[RagHit]:
        q = (query or "").strip()
        if not q:
            return []
        chunks = self.store.list_knowledge_chunks()
        if not chunks:
            return []

        # dense：bge 余弦
        qv = self.embedder.encode([q])[0]
        dense: list[tuple[float, int]] = []
        for c in chunks:
            blob = c.get("embedding")
            if not blob:
                continue
            mv = np.frombuffer(blob, dtype="float32")
            if mv.shape[0] != qv.shape[0]:
                continue
            dense.append((float(mv @ qv), c["id"]))
        dense.sort(reverse=True)
        dense_rank = {cid: i + 1 for i, (_, cid) in enumerate(dense)}
        dense_sim = {cid: s for s, cid in dense}

        # lexical：字符 bigram BM25
        docs_terms = [char_ngrams(f"{c['heading']} {c['text']}") for c in chunks]
        n_docs = len(docs_terms)
        avgdl = sum(len(t) for t in docs_terms) / max(n_docs, 1)
        df: Counter = Counter()
        for d in docs_terms:
            df.update(set(d))
        q_terms = list(dict.fromkeys(char_ngrams(q)))
        lex_scores: list[float] = []
        for d in docs_terms:
            tf = Counter(d)
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
                s += idf * f * (self.bm25_k1 + 1) / (
                    f + self.bm25_k1 * (1 - self.bm25_b + self.bm25_b * len(d) / max(avgdl, 1e-9))
                )
            lex_scores.append(s)
        lex_pairs = sorted(
            [(s, chunks[i]["id"]) for i, s in enumerate(lex_scores) if s > 0], reverse=True
        )
        lex_rank = {cid: i + 1 for i, (_, cid) in enumerate(lex_pairs)}

        # RRF 融合
        hits: list[RagHit] = []
        for c in chunks:
            cid = c["id"]
            rrf = 0.0
            if cid in dense_rank:
                rrf += self.w_dense / (self.rrf_k + dense_rank[cid])
            if cid in lex_rank:
                rrf += self.w_lex / (self.rrf_k + lex_rank[cid])
            if rrf <= 0:
                continue
            hits.append(
                RagHit(
                    chunk_id=cid,
                    doc_id=c["doc_id"],
                    doc_key=c["doc_key"],
                    title=c["title"] or "",
                    heading=c["heading"] or "",
                    text=c["text"],
                    dense_sim=dense_sim.get(cid, 0.0),
                    dense_rank=dense_rank.get(cid),
                    lex_rank=lex_rank.get(cid),
                    rrf=rrf,
                )
            )
        hits.sort(key=lambda h: h.rrf, reverse=True)
        return hits[: (top_k or self.top_k)]

    def build_block(self, query: str) -> str:
        hits = self.search(query)
        if not hits:
            return ""
        parts: list[str] = []
        for i, h in enumerate(hits, 1):
            head = f"[{i}] {h.title}"
            if h.heading:
                head += f" · {h.heading}"
            parts.append(f"{head}\n{h.text}")
        return truncate_text("\n\n".join(parts), self.token_cap)
