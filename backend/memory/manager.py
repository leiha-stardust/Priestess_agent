from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from backend.core.context_manager import truncate_text

KINDS = ("profile", "preference", "event", "relation")


@dataclass
class MemoryHit:
    id: int
    kind: str
    content: str
    importance: float
    similarity: float
    score: float


def _age_days(created_at: str | None) -> float:
    if not created_at:
        return 0.0
    try:
        t = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - t).total_seconds() / 86400.0)
    except Exception:
        return 0.0


class MemoryManager:
    """长期记忆：抽取 → 去重/更新 → 存储 → 检索打分 → 注入记忆块。"""

    def __init__(
        self,
        store,
        embedder,
        extractor=None,
        *,
        recall_k: int = 5,
        min_similarity: float = 0.50,
        duplicate_sim: float = 0.90,
        supersede_candidate_sim: float = 0.60,
        supersede_rule_sim: float = 0.68,
        memory_token_cap: int = 220,
        half_life_days: float = 14.0,
        weights: tuple[float, float, float] = (0.6, 0.25, 0.15),
    ):
        self.store = store
        self.embedder = embedder
        self.extractor = extractor
        self.recall_k = recall_k
        self.min_similarity = min_similarity
        self.duplicate_sim = duplicate_sim
        self.supersede_candidate_sim = supersede_candidate_sim
        self.supersede_rule_sim = supersede_rule_sim
        self.memory_token_cap = memory_token_cap
        self.half_life_days = half_life_days
        self.w_sim, self.w_recency, self.w_importance = weights

    # ---------- writing ----------
    async def remember_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str = "",
        source_message_id: int | None = None,
    ) -> list[dict]:
        if self.extractor is None or not (user_text or "").strip():
            return []
        candidates = await self.extractor.extract(
            user_text=user_text, assistant_text=assistant_text
        )
        return await self.apply_candidates(
            candidates, source_session_id=session_id, source_message_id=source_message_id
        )

    async def apply_candidates(
        self,
        candidates: list[dict],
        *,
        source_session_id: str | None = None,
        source_message_id: int | None = None,
    ) -> list[dict]:
        results: list[dict] = []
        for c in candidates or []:
            op = str(c.get("op") or "add").lower()
            if op == "noop":
                continue
            if op == "delete":
                tid = c.get("target_id")
                ok = bool(tid and str(tid).isdigit() and self.store.delete_memory(int(tid)))
                results.append({"action": "delete" if ok else "delete_miss", "target_id": tid})
                continue

            content = (c.get("content") or "").strip()
            if not content:
                continue
            kind = c.get("kind") or "profile"
            if kind not in KINDS:
                kind = "profile"
            try:
                importance = float(c.get("importance", 0.5))
            except Exception:
                importance = 0.5
            importance = max(0.0, min(1.0, importance))

            if op == "update":
                tid = c.get("target_id")
                if tid and str(tid).isdigit():
                    self.store.close_memory(int(tid))

            emb = self.embedder.encode([content])[0]
            # 去重/取代要跨 kind 比较：同一件事可能被标成 preference 或 event
            active = self.store.list_memories()
            best, best_sim = None, -1.0
            for m in active:
                sim = self._sim(m, emb)
                if sim > best_sim:
                    best, best_sim = m, sim

            if best is not None and best_sim >= self.duplicate_sim:
                results.append({"action": "skip", "reason": "duplicate", "similar_to": best["id"]})
                continue
            if best is not None and best_sim >= self.supersede_candidate_sim:
                if await self._should_supersede(best["content"], content, best_sim):
                    self.store.close_memory(best["id"])
                    mid = self.store.add_memory(
                        kind=kind,
                        content=content,
                        source_session_id=source_session_id,
                        source_message_id=source_message_id,
                        importance=importance,
                        embedding=emb.tobytes(),
                    )
                    results.append({"action": "supersede", "old_id": best["id"], "id": mid})
                    continue

            mid = self.store.add_memory(
                kind=kind,
                content=content,
                source_session_id=source_session_id,
                source_message_id=source_message_id,
                importance=importance,
                embedding=emb.tobytes(),
            )
            results.append({"action": "add", "id": mid})
        return results

    async def _should_supersede(self, old_content: str, new_content: str, sim: float) -> bool:
        """有判定器（模型）就问它；没有就退回相似度规则。"""
        if self.extractor is not None and hasattr(self.extractor, "adjudicate"):
            try:
                return bool(await self.extractor.adjudicate(old_content, new_content))
            except Exception:
                return False
        return sim >= self.supersede_rule_sim

    # ---------- reading ----------
    @staticmethod
    def _query_variants(query: str) -> list[str]:
        """一句话里问了多件事时，按标点拆开分别检索（再加整句）。"""
        import re

        parts = [p.strip() for p in re.split(r"[？?。！!；;\n]+", query) if p.strip()]
        parts = parts or [query.strip()]
        out: list[str] = []
        for p in parts:
            out.append(p if p.startswith("用户") else "用户：" + p)
        if len(parts) > 1:
            whole = query.strip()
            out.append(whole if whole.startswith("用户") else "用户：" + whole)
        return out

    def _vec(self, m: dict) -> np.ndarray:
        blob = m.get("embedding")
        if blob:
            mv = np.frombuffer(blob, dtype="float32")
            if mv.size:
                return mv
        return self.embedder.encode([m["content"]])[0]

    def recall(self, query: str, k: int | None = None, min_similarity: float | None = None) -> list[MemoryHit]:
        q = (query or "").strip()
        if not q:
            return []
        # 记忆文本都是「用户……」句式；给问句加同样的前缀 + 拆分多问句，bge 相似度分离更好
        qv_mat = self.embedder.encode(self._query_variants(q))
        threshold = self.min_similarity if min_similarity is None else min_similarity
        hits: list[MemoryHit] = []
        for m in self.store.list_memories():
            mv = self._vec(m)
            if mv.shape[0] != qv_mat.shape[1]:
                continue
            sim = float(np.max(qv_mat @ mv))
            if sim < threshold:
                continue
            recency = math.exp(-_age_days(m.get("created_at")) / self.half_life_days)
            importance = float(m.get("importance") or 0.5)
            score = self.w_sim * sim + self.w_recency * recency + self.w_importance * importance
            hits.append(
                MemoryHit(
                    id=m["id"],
                    kind=m["kind"],
                    content=m["content"],
                    importance=importance,
                    similarity=sim,
                    score=score,
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: (k or self.recall_k)]

    def build_block(self, query: str) -> str:
        hits = self.recall(query)
        if not hits:
            return ""
        text = "\n".join(f"- [{h.kind}] {h.content}" for h in hits)
        return truncate_text(text, self.memory_token_cap)

    # ---------- helpers ----------
    def _sim(self, m: dict, qv: np.ndarray) -> float:
        blob = m.get("embedding")
        if blob:
            mv = np.frombuffer(blob, dtype="float32")
            if mv.shape[0] == qv.shape[0]:
                return float(mv @ qv)
        mv = self.embedder.encode([m["content"]])[0]
        return float(mv @ qv)
