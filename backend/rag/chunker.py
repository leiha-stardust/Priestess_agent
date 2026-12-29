from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    heading: str
    text: str


def _split_long(body: str, max_chars: int) -> list[str]:
    """按句切：中文标点后断开，再按 max_chars 打包。"""
    sents = re.split(r"(?<=[。！？!?；;\n])", body)
    out: list[str] = []
    buf = ""
    for s in sents:
        if not s:
            continue
        if buf and len(buf) + len(s) > max_chars:
            out.append(buf.strip())
            buf = s
        else:
            buf += s
    if buf.strip():
        out.append(buf.strip())
    final: list[str] = []
    for p in out:
        p = p.strip()
        while len(p) > max_chars:
            final.append(p[:max_chars])
            p = p[max_chars:]
        if p:
            final.append(p)
    return final


def split_markdown(text: str, max_chars: int = 450) -> list[Chunk]:
    """按 Markdown 标题分节；每节正文再按句子切成 <= max_chars 的块。"""
    chunks: list[Chunk] = []
    cur_heading = ""
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        for piece in _split_long(body, max_chars):
            chunks.append(Chunk(heading=cur_heading, text=piece))

    for line in (text or "").splitlines():
        if line.startswith("#"):
            flush()
            cur_heading = line.lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    return [c for c in chunks if c.text.strip()]
