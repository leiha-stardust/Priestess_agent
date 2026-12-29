from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class TraceWriter:
    """每次调用追加一行 JSON 到 traces/<session>.jsonl，方便人直接看。"""

    def __init__(self, trace_dir: str = "traces"):
        self.dir = Path(trace_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, session_id: str, step: int, kind: str, payload: dict, latency_ms: float = 0.0) -> None:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "session": session_id,
            "step": step,
            "kind": kind,
            "latency_ms": round(latency_ms, 1),
            "payload": payload,
        }
        path = self.dir / f"{session_id}.jsonl"
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
