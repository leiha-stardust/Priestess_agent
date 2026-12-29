# Harness 构建指南（W1 竖切片）

> 一句话：**模型是策略（policy），Harness 是它之外的一切**——拼上下文、解析输出、校验并执行工具、控制轮数/超时、存状态、记 trace、再喂回模型，直到结束。

## 1. 一次请求在 Harness 里的完整生命周期

```
用户输入
  → 建消息：system(角色卡) + 记忆块 + 知识块 + 历史 + 本轮 user
  → ContextManager 按 token 预算裁剪（超了就砍最老的历史 / 用摘要替换）
  → ModelAdapter.chat(messages, tools=registry.specs(), stream=True)
      ├─ 产出文本增量 → 推给前端/CLI
      └─ 产出 tool_calls → 进入工具分支
  → ToolRegistry.validate(name, args_json)      # JSON Schema；失败不抛异常，返回错误串
  → 权限检查（auto / confirm / deny）
  → 执行（超时、异常捕获）→ 结果作为 role=tool 消息回填
  → 回到 ModelAdapter.chat(...)                # 最多 MAX_STEPS 轮
  → 终止（无 tool_calls / 达上限 / 重复调用 / 超时）
  → 持久化消息 + 写 trace +（异步）摘要/记忆
```

## 2. W1 目录与模块（只做这些）

```
backend/
  config.py          pydantic-settings：base_url, model, ctx, max_steps, timeouts, db_path
  schemas.py         Message / ToolCall / AgentEvent / TraceRecord
  llm/base.py        ModelAdapter Protocol + ModelEvent
  llm/openai_compat.py   llama-server 适配（SSE 流、tool_calls 增量拼接、usage）
  core/prompt_manager.py 读 characters/presever.md 生成 system prompt
  core/context_manager.py token 预算 + 裁剪 + 块拼装
  core/agent_loop.py 主循环（上面那段流程）
  tools/registry.py  ToolSpec + 校验 + 权限 + 超时 + 执行
  tools/builtin/time_tool.py, notes.py
  db/store.py        SQLite：sessions / messages / traces
  obs/trace.py       每步一条记录
  cli.py             命令行对话（W1 的界面）
characters/presever.md  角色卡
tests/
  test_tool_registry.py
  test_context_manager.py
  test_agent_loop.py   ← 用 FakeModelAdapter，不依赖真模型
```

## 3. 核心契约（先定接口，再写实现）

```python
@dataclass
class ToolSpec:
    name: str
    description: str         # 必须写"什么时候必须调用"（Day-1 实测：描述弱 → 不调用）
    parameters: dict         # JSON Schema，尽量给 required
    permission: Literal["auto", "confirm", "deny"] = "auto"
    timeout_s: float = 5.0
    handler: Callable[[dict], Awaitable[str]]

class ModelAdapter(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None, *, stream: bool = True) -> AsyncIterator[ModelEvent]: ...
    # ModelEvent: TextDelta | ToolCallsComplete | Usage | Done(reason)

class AgentLoop:
    def run(self, session_id: str, user_input: str) -> AsyncIterator[AgentEvent]: ...
```

## 4. 7 个小步，每步都有可验证的产物

| 步 | 做什么 | 怎么验 |
|---|---|---|
| 1 | `schemas.py` + `ModelAdapter` Protocol + `chars/presever.md` 角色卡 | 类型/字段自洽；角色卡能生成 system prompt |
| 2 | `OpenAICompatAdapter`（SSE 解析：content delta、tool_calls delta 按 index 累加、usage、finish_reason） | 对真 llama-server 跑通：流式文本 + 能拿到 tool_calls |
| 3 | `ToolRegistry`：注册 / JSON Schema 校验 / 权限 / 超时 / 异常→错误串 | 单测：合法、缺参、未知工具、超时、deny |
| 4 | `AgentLoop`：拼上下文 → 调模型 → 工具分支 → 回填 → 终止条件 | 用 FakeModel 单测：正常两轮、MAX_STEPS、重复调用、参数错误 |
| 5 | `context_manager`：token 预算（总 8192：system~600 / 记忆~300 / 知识~800 / 历史其余 / 输出预留 800） | 单测：历史超预算会被裁剪 |
| 6 | `db/store.py` + trace：sessions / messages / traces | 重开进程能读回历史；trace 文件可读 |
| 7 | `cli.py`：`python -m backend.cli`，支持续聊 | 真模型 3 轮对话：能触发 `get_time`/`note_create`，工具过程可见 |

**W1 验收**：`pytest` 全绿（不依赖真模型）；真 llama-server 下"现在几点了" → get_time → 回答；"帮我记下…" → note_create → 回答；`traces/` 有记录。

## 5. 写死的护栏（不要省）

- `MAX_STEPS = 6`；整回合墙钟超时 60s；单工具 5s；上下文 token 上限 8192
- 参数必须过 JSON Schema；未知工具名直接拒绝
- 同名同参连续 ≥2 次 → 终止（防死循环）
- 工具异常/超时转成可读字符串回给模型，**不让异常打穿循环**
- 模型输出不可信：模型只能说"我想调用 X"，执行权永远在 Harness
- 非思考模式：请求里 `chat_template_kwargs: {"enable_thinking": false}`（服务端已带 `--reasoning-budget 0`）
- token 估算 v1：中文按 1 字≈1 token，英文 4 字符≈1 token；够用了

## 6. 流式 + 工具调用的解析要点

- `stream=True` 时 tool_calls 是**分片**到达的：按 `index` 累加 `function.name` 和 `function.arguments` 字符串，`finish_reason == "tool_calls"` 时才是完整的
- 文本增量直接推给上层；两者可能同一条响应里都出现
- 结束时必须把 `assistant` 那条（含 tool_calls）原样写入历史，再写 `tool` 消息，否则多轮工具调用会出错

## 7. W1 明确不做

记忆抽取/RAG、FastAPI 与前端、LangChain/LangGraph、多 Agent、工具权限确认 UI（先做 auto/deny 两档）。

## 8. 学习资料（按这个顺序，总时长控制在 2–3 小时）

1. **Anthropic《Building effective agents》** — 先建立"workflow vs agent、工具=契约"的直觉
   https://www.anthropic.com/engineering/building-effective-agents
2. **DeepLearning.AI《Agent Harness Engineering: Build an agent by wrapping an LLM with a harness》**（Andrew Ng，1h03m，2026-12-16 更新）
   https://www.deeplearning.ai/courses/agent-harness-engineering
3. **Decoding AI《Building a Coding Agent From Scratch》** 开源课（8 篇文 + 6 视频 + 代码，Apache-2.0）
   https://github.com/itsdecodingai/building-a-coding-agent-from-scratch-course
4. **Anthropic《Effective context engineering for AI agents》** + **《Effective harnesses for long-running agents》**
   https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
   https://www.anthropic.com/research/effective-harnesses-for-long-running-agents
5. **Hugging Face Agents Course**（免费，工具调用基础 + smolagents）
   https://github.com/huggingface/agents-course
6. **12-Factor Agents**（Dex Horthy）— 可靠性设计清单
   https://github.com/humanlayer/12-factor-agents
7. **mini-swe-agent** — 约 100 行核心循环的极简 harness，读源码
   https://github.com/SWE-agent/mini-swe-agent

> 只上 1、2 两门 + 读 7 的源码就够了；其余按需。别把时间花在看课上而不是写循环上。
