from __future__ import annotations

import json

from backend.schemas import Message, ModelResult

EXTRACT_SYSTEM = """你是一个记忆抽取器：读用户说的话，把它值得长期记住的事实抽出来。
值得记的：身份、专业、职业、住址、喜好与厌恶、习惯、计划、重要事件、称呼与关系约定。
不记的：寒暄、闲聊，以及用户的疑问句/请求（「我叫什么？」「帮我查一下」这种不是事实，不要抽取）。
每条写成第三人称一句话「用户……」，并给出 kind（profile/preference/event/relation）和 importance（0~1）。
输出 JSON：{"memories":[{"kind":"...","content":"...","importance":0.6}]}
没有值得记的时输出 {"memories":[]}。只输出 JSON。

例子：
用户：我喜欢喝拿铁。→ {"memories":[{"kind":"preference","content":"用户喜欢喝拿铁","importance":0.6}]}
用户：我最近在准备考研。→ {"memories":[{"kind":"event","content":"用户最近在准备考研","importance":0.7}]}
用户：我上周买了一台机械键盘。→ {"memories":[{"kind":"event","content":"用户上周买了一台机械键盘","importance":0.5}]}
用户：今天天气不错。→ {"memories":[]}"""

# 只给用户的话：助手回复会把「小明」这类事实带偏
PROMPT_TEMPLATE = """用户：{user}
输出 JSON："""

SUPERSEDE_SYSTEM = """你判断一条新信息是否「取代」了一条旧记忆。

取代（YES）＝ 旧信息不再成立：改主意、搬家、换喜好、状态改变、纠正错误。
不取代（NO）＝ 旧信息仍然成立：新信息只是补充细节、同一件事的进展、或无关内容。

例子：
旧记忆：用户住在北京。
新信息：用户搬到上海了。
YES

旧记忆：用户想找一份 Agent 开发的工作。
新信息：用户决定去读研。
YES

旧记忆：用户喜欢喝拿铁。
新信息：用户改喝美式了，不喝拿铁了。
YES

旧记忆：用户最近在准备考研。
新信息：用户想考计算机方向的研究生。
NO

旧记忆：用户上个月开始学吉他。
新信息：用户这个月已经能弹一首曲子了。
NO

只输出 YES 或 NO。"""

SUPERSEDE_PROMPT = """旧记忆：{old}
新信息：{new}
只输出 YES 或 NO。"""


def parse_extraction(text: str) -> list[dict]:
    if not text:
        return []
    s = text.strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return []
    try:
        obj = json.loads(s[i : j + 1])
    except Exception:
        return []
    if not isinstance(obj, dict):
        return []
    items = obj.get("memories")
    if not isinstance(items, list):
        return []
    return [it for it in items if isinstance(it, dict)]


class MemoryExtractor:
    def __init__(self, adapter):
        self.adapter = adapter

    async def _complete(self, system: str, user: str) -> str:
        text = ""
        try:
            async for ev in self.adapter.chat(
                [Message("system", system), Message("user", user)], tools=None, stream=False
            ):
                if isinstance(ev, ModelResult):
                    text = ev.text
        except Exception:
            return ""
        return text or ""

    async def extract(
        self,
        *,
        user_text: str,
        assistant_text: str = "",
        existing: list[dict] | None = None,
    ) -> list[dict]:
        prompt = PROMPT_TEMPLATE.format(user=(user_text or "")[:1500])
        return parse_extraction(await self._complete(EXTRACT_SYSTEM, prompt))

    async def adjudicate(self, old_content: str, new_content: str) -> bool:
        """新信息是否推翻旧记忆：YES / NO。失败按 NO 处理（保守）。"""
        prompt = SUPERSEDE_PROMPT.format(old=old_content, new=new_content)
        text = (await self._complete(SUPERSEDE_SYSTEM, prompt)).strip().upper()
        return text.startswith("YES")
