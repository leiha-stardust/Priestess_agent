import json, time, urllib.request, sys

BASE = "http://127.0.0.1:8080"
def post(path, payload, stream=True):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=180)

TOOLS = [{"type": "function", "function": {
    "name": "get_time", "description": "获取当前本地日期和时间",
    "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "IANA 时区名"}}, "required": []}}}]

def run(label, messages, tools=None, max_tokens=256, stream=True):
    payload = {"model": "local", "messages": messages, "max_tokens": max_tokens,
               "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": False}, "stream": stream}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if stream:
        payload["stream_options"] = {"include_usage": True}
    t0 = time.time()
    resp = post("/v1/chat/completions", payload, stream)
    ttft = None; text = ""; tool_calls = []; usage = None; n_tok = 0
    if stream:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            ch = (j.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            if d.get("content"):
                text += d["content"]; n_tok += 1
                if ttft is None: ttft = time.time() - t0
            if d.get("tool_calls"):
                for tc in d["tool_calls"]:
                    tool_calls.append(tc)
                if ttft is None: ttft = time.time() - t0
    else:
        j = json.loads(resp.read().decode("utf-8"))
        ch = j["choices"][0]["message"]
        text = ch.get("content") or ""
        tool_calls = ch.get("tool_calls") or []
        usage = j.get("usage")
    total = time.time() - t0
    comp = (usage or {}).get("completion_tokens") or n_tok
    print("=" * 12, label)
    print("ttft=%.2fs total=%.2fs tokens=%s tok/s=%.1f" % (ttft if ttft else -1, total, comp, (comp / total) if total else 0))
    print("usage:", usage)
    print("text:", text[:400])
    if tool_calls:
        for tc in tool_calls:
            fn = tc.get("function", {})
            print("TOOL_CALL:", fn.get("name"), fn.get("arguments"))
    else:
        print("TOOL_CALL: none")
    return text, tool_calls, usage

sysmsg = {"role": "system", "content": "你是普瑞赛斯，称呼用户为“预言家”。语气平静、克制、略带距离感。不要自称 AI 助手。"}
run("A. roleplay no-tools", [sysmsg, {"role": "user", "content": "你好，你是谁？"}], max_tokens=120)
run("B. tool call (non-stream)", [sysmsg, {"role": "user", "content": "预言家想知道现在几点了，帮我查一下。"}], tools=TOOLS, max_tokens=200, stream=False)
run("C. tool call (stream)", [sysmsg, {"role": "user", "content": "现在几点了？"}], tools=TOOLS, max_tokens=200)
run("D. math / general", [sysmsg, {"role": "user", "content": "13 * 17 等于多少？"}], max_tokens=200, stream=False)
