# W1 报告：Harness 竖切片（2026-12-29）

## 交付物

| 文件 | 职责 |
|---|---|
| `backend/config.py` | pydantic-settings，`PRESERVER_` 前缀环境变量 / .env |
| `backend/schemas.py` | Message / ToolCallRequest / ModelDelta / ModelResult / AgentEvent |
| `backend/llm/base.py` | ModelAdapter Protocol（唯一模型抽象） |
| `backend/llm/openai_compat.py` | 连 llama-server /v1/chat/completions；SSE 流式；tool_calls 按 index 累加；非思考模式 |
| `backend/core/prompt_manager.py` | 角色卡 → system prompt（按 mtime 缓存） |
| `backend/core/context_manager.py` | token 估算、预算裁剪（按轮切）、memory/knowledge 截断注入 |
| `backend/core/agent_loop.py` | 主循环：装配 → 调模型 → 校验/权限/执行工具 → 回填 → 终止条件；trace |
| `backend/tools/registry.py` | ToolSpec；JSON Schema 校验（jsonschema）；permission auto/confirm/deny；超时；异常→错误串 |
| `backend/tools/builtin/time_tool.py` | `get_time`（required timezone） |
| `backend/tools/builtin/notes.py` | `note_create` / `note_list` / `note_delete` |
| `backend/db/store.py` | SQLite：sessions / messages / traces / notes |
| `backend/obs/trace.py` | traces/<session>.jsonl 追加写 |
| `backend/cli.py` | `python -m backend.cli` 命令行对话 |
| `characters/presever.md` | 角色卡 v1（原创改写） |
| `tests/` | 27 个 pytest，FakeModelAdapter 不依赖真模型 |
| `scripts/w1_smoke.py` | 真模型 4 轮冒烟 |

## 验证

- `pytest -q` → **27 passed**（tool_registry 13 + context_manager 6 + agent_loop 8）
- 真模型（llama-server + Qwen3.5-4B-Q4_K_M，8192 ctx）4 轮冒烟：

| 轮 | 用户 | 行为 | 结果 |
|---|---|---|---|
| 1 | 你好，你是谁？ | 无工具 | 普瑞赛斯口吻回答（in=984 out=26，1.47s） |
| 2 | 现在上海几点了？ | `get_time {"timezone":"Asia/Shanghai"}` | 正确转述时间（0.75s） |
| 3 | 帮我把「明天下午三点交作业」记到备忘录里。 | `note_create` | 已记下（0.75s） |
| 4 | 我刚才让你记了什么？ | `note_list` | 正确复述（0.61s） |

- trace 文件：`traces/<sid>.jsonl`；notes 落库 `data/preserver.db`
- CLI：`python -m backend.cli` 可启动、/exit 正常退出

## 已知限制（留给后续 W2+）

- memory / knowledge 块参数已留好，W1 传空串（W2/W3 接上）
- 无 FastAPI 前端（W6）
- 重复调用检测用「整轮内同名同参的 set」（不是严格“连续”）
- token 估算为字符启发式，不是真 tokenizer
