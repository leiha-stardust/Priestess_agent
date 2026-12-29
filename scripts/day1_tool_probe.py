import json, time, urllib.request

BASE = "http://127.0.0.1:8080"
def call(messages, tools=None, max_tokens=300, temperature=0.3, extra=None):
    payload = {"model": "local", "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
               "chat_template_kwargs": {"enable_thinking": False}, "stream": False}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if extra: payload.update(extra)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.time()
    j = json.loads(urllib.request.urlopen(req, timeout=180).read().decode("utf-8"))
    dt = time.time() - t0
    m = j["choices"][0]["message"]
    fin = j["choices"][0].get("finish_reason")
    return m, fin, j.get("usage"), dt

TOOLS = [
 {"type": "function", "function": {"name": "get_time", "description": "获取指定时区的当前本地日期与时间。当用户询问现在几点、今天星期几、当前日期时必须调用。",
   "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "IANA 时区名，例如 Asia/Shanghai"}}, "required": ["timezone"]}}},
 {"type": "function", "function": {"name": "create_note", "description": "创建一条备忘录。当用户要求记下某件事时必须调用。",
   "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
]
sysmsg = {"role": "system", "content": "你是普瑞赛斯，称呼用户为“预言家”。你有一个可用工具列表，需要时调用。不要自称 AI 助手。"}

tests = [
  ("E explicit", [sysmsg, {"role": "user", "content": "调用 get_time 工具，告诉我现在上海几点。"}]),
  ("F natural time", [sysmsg, {"role": "user", "content": "现在上海几点了？"}]),
  ("G note", [sysmsg, {"role": "user", "content": "帮我把“明天下午三点交作业”记到备忘录里。"}]),
  ("H english tool ask", [sysmsg, {"role": "user", "content": "What time is it in Shanghai right now? Use the get_time tool."}]),
]
for name, msgs in tests:
    m, fin, usage, dt = call(msgs, TOOLS)
    print("=" * 10, name, "finish=", fin, "dt=%.2fs" % dt)
    print("content:", repr((m.get("content") or "")[:500]))
    print("tool_calls:", json.dumps(m.get("tool_calls"), ensure_ascii=False) if m.get("tool_calls") else None)
    if m.get("reasoning_content"): print("reasoning:", m["reasoning_content"][:200])
