from __future__ import annotations

from pathlib import Path


class PromptManager:
    """角色卡 → system prompt。文件改了会自动重新读。"""

    def __init__(self, character_path: str):
        self.path = Path(character_path)
        self._cache_mtime: float | None = None
        self._cache: str = ""

    def system_prompt(self) -> str:
        if not self.path.exists():
            raise FileNotFoundError(f"角色卡不存在: {self.path}")
        mtime = self.path.stat().st_mtime
        if mtime != self._cache_mtime:
            body = self.path.read_text(encoding="utf-8").strip()
            self._cache = "以下是你的角色设定与行为规范，请严格按此扮演，不要出戏。\n\n" + body
            self._cache_mtime = mtime
        return self._cache
