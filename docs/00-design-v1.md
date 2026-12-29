# Preserver-Agent 设计方案 v1

> 状态：立项草案（2026-12）。本文件是项目总纲：模型、边界、接口、数据、评测、路线图都以它为准；改设计就地更新并记变更。
> 针对 ChatGPT 版建议的采纳与修正见 §2。

## 0. 一句话定位

**Preserver-Agent：基于 Qwen3.5-4B（LoRA 角色微调）的本地化角色智能体——自己实现的 Agent Harness + 长期记忆 + 角色知识库 RAG + 工具调用 + 系统化评测，全部在单台 8GB 笔记本上跑通。**

求职叙事：不是"我微调了一个模型"，而是"我交付了一个可评测的本地 Agent 系统，模型层、记忆层、工具层、评测层都能讲清设计与数据"。

## 1. 硬约束与已核实事实

### 1.1 开发机（已实测）
- Windows；NVIDIA GeForce RTX 4060 Laptop GPU，**8 GB VRAM**
- Python 3.11.7（Anaconda base，当前未装 torch）；Node v24.19；git 2.51
- 工作目录 `D:\LeiHaoYang\Desktop\puruisis`（空）
- **8 GB 显存是全部技术选型的第一约束。**

### 1.2 模型 / 工具链现状（2026-12 在 HuggingFace 与仓库核实）
- 当前小尺寸 Qwen 是 **Qwen3.5 系列**（2026-02）：**Qwen3.5-2B / 4B / 9B**（更大还有 27B、35B-A3B、122B、397B），**Apache-2.0**。
  - 原生上下文 262,144；统一视觉-语言（纯文本可不用视觉塔）；**Gated DeltaNet + Gated Attention 混合结构**（每 4 层只有 1 层全注意力 → KV cache 小，长上下文便宜）；thinking / non-thinking 可切；官方主打 tool calling。
  - 官方卡片（Instruct / non-thinking，MMLU-Pro）：**Qwen3.5-4B 79.1**，Qwen3.5-2B 55.3；对照 Qwen3-1.7B 40.2、Qwen3-4B-2507 69.6。
- 现成 GGUF：`unsloth/Qwen3.5-4B-GGUF` → `Qwen3.5-4B-Q4_K_M.gguf` **2614 MB**、`Q5_K_M` 2998 MB、`Q6_K` 3363 MB（`mmproj-*.gguf` 是视觉塔，纯文本不加载）。
- llama.cpp：转换包 `conversion/__init__.py` 已列 `Qwen3_5ForCausalLM / Qwen3_5ForConditionalGeneration`，`src/llama-model.cpp` 有 `qwen35` 架构 → **可转可跑**（细节 Day-1 亲测，见 §7 W0）。
- transformers 已有 `modeling_qwen3_5.py`；Unsloth README 列出了 Qwen3.5-4B 与 Windows。
- **Qwen3-1.7B（GPT 方案里的基座）是 2025-03 的模型，已过时。**

## 2. 对上一版建议的 6 处修正

| # | GPT 方案 | 本方案 | 为什么 |
|---|---|---|---|
| 1 | 基座 Qwen3-1.7B | **Qwen3.5-4B**（2B 兜底） | 代际差距；4B 的推理/工具能力才撑得起 Agent；Q4_K_M 2.6GB 在 8GB 里有余量 |
| 2 | 第 2–3 周先微调，第 4–5 周才写 Harness | **反过来：Harness + 评测先跑通，再微调** | 微调前必须已有"尺子"（同一 prompt 模板、同一评测题），否则证明不了微调有效，也发现不了微调把工具能力打坏 |
| 3 | 微调后的模型同时负责聊天+工具 | **把 tool-call 轨迹混进 SFT 数据**（约 10–15%），按评测选 checkpoint | 纯风格 SFT 会让小模型的工具调用退化，这是真实风险 |
| 4 | 没算显存 | §3 给出 8GB 预算表与必测项 | 8GB 是硬约束，先算账再动手 |
| 5 | RAG 存"角色背景资料" | 语料 = **自己写的角色笔记/剧情摘要**（30–80 chunk），并做检索评测 | 游戏原文有版权与噪声问题；小语料也便于解释 recall@k |
| 6 | MVP 13 项 + 后期音视频/MCP/多角色 | **砍到 8 项 Must**，UI 走极简版 | 单人 6–8 周，贪多必烂尾；多 Agent / MCP / 语音一律不做 |

## 3. 8GB 预算表

| 用途 | 配置 | 估占用 |
|---|---|---|
| 日常推理 | Qwen3.5-4B Q4_K_M（2.6GB），ctx 8192，`-ngl 99` | ≈3.2–3.8 GB |
| 质量档推理 | Qwen3.5-4B Q5_K_M（3.0GB），ctx 8192 | ≈3.6–4.2 GB |
| 兜底小模型 | Qwen3.5-2B Q4_K_M（约 1.6GB） | ≈2 GB |
| 训练 | Qwen3.5-4B 4-bit QLoRA（Unsloth），seq 1024–2048，bs 1，grad acc 8–16 | 峰值 6–8 GB，**紧**；OOM 就降 seq 或换 2B |
| Embedding | bge-small-zh-v1.5（CPU） | 不计显存 |
| 合并/转换 | CPU 侧完成；merge 需约 8–10GB 磁盘 | 磁盘 |

> 训练与推理不要同时开；训练前先关 llama-server。

## 4. 系统架构

### 4.1 进程与端口

```
llama-server  127.0.0.1:8080   ← 本地推理（OpenAI 兼容 /v1/chat/completions，流式，--jinja 工具调用）
     ↑ HTTP
FastAPI 后端  127.0.0.1:8000   ← Agent Harness + API（SSE）
     ↑ SSE/HTTP
Web 前端      FastAPI 托管静态页（Vite/React 可选）
```

### 4.2 模块边界（backend/）

| 模块 | 职责 | 明确不做 |
|---|---|---|
| `llm/model_adapter.py` | 唯一知道推理服务协议的地方；chat + tools + stream → 统一事件 | 不拼 prompt、不管记忆 |
| `core/prompt_manager.py` | 角色卡（system prompt）版本管理；各 block 模板 | 不裁剪历史 |
| `core/context_manager.py` | token 预算分配、历史裁剪、摘要注入、RAG/记忆块拼装 | 不做检索、不写库 |
| `core/agent_loop.py` | 回合循环、终止条件、事件流 | 不实现具体工具 |
| `tools/registry.py` | ToolSpec 注册、JSON Schema 校验、权限、超时执行 | 模型不能直接执行任何东西 |
| `memory/*` | 长期记忆写入/检索/删除/摘要 | 不决定上下文预算 |
| `rag/*` | 切块、embedding、检索（+可选 rerank） | 不组装 prompt |
| `db/*` | SQLite schema、仓储层 | 无业务逻辑 |
| `eval/*` | 固定评测集、跑法、指标、报告 | 与线上共用同一 Harness |
| `obs/trace.py` | 每次请求一条 JSONL trace | — |

### 4.3 核心契约（骨架）

```python
@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict          # JSON Schema
    permission: Literal["auto", "confirm", "deny"]
    timeout_s: float = 5.0
    handler: Callable[[dict], Awaitable[str]]   # 入参已校验

class ModelAdapter(Protocol):
    async def chat(self, messages: list[dict], tools: list[dict] | None, *,
                   stream: bool) -> AsyncIterator[ModelEvent]: ...
    # ModelEvent ∈ {TextDelta, ToolCallRequest, Usage, Done}

class AgentLoop:
    async def run(self, session_id: str, user_input: str) -> AsyncIterator[AgentEvent]: ...
```

### 4.4 Agent Loop（写死护栏）

```
history + system(角色卡) + memory_block + rag_block → ContextManager 按预算裁剪
for step in 1..MAX_STEPS(=6):
    out = model.chat(messages, tools=registry.specs(), stream=True)
    if out.tool_calls:
        for call in out.tool_calls:
            t = registry.validate(call)        # Schema 校验；失败 → 错误消息回给模型
            if t.permission == "deny": 拒绝并把原因回给模型
            结果 = await registry.execute(t)     # 超时/异常都变成可读错误串
            messages.append(tool 消息)
        if 同名同参调用连续出现 ≥2 次: 终止循环
        continue
    输出最终回答 → break
持久化消息 + 写 trace +（异步）更新摘要 / 提取记忆
```

硬性护栏：`MAX_STEPS=6`、单工具超时 5s、整体回合超时 60s、单回合 token 上限、参数必须过 JSON Schema。**模型输出 JSON 不等于可以执行。**

### 4.5 v1 工具清单（只做 4 个）

| 工具 | 权限 | 说明 |
|---|---|---|
| `get_time` | auto | 时间/日期（最小闭环） |
| `note_create / note_list / note_delete` | auto | 备忘录（持久化 + 删除） |
| `todo_add / todo_list / todo_complete` | auto | 待办 |
| `search_knowledge` | auto | 知识库检索（也可由 Harness 自动注入） |

可选第 5 个：`search_files`（限 workspace、只读）——展示路径白名单。**不做 shell 执行。**

### 4.6 SQLite 最小集

```sql
sessions(id, character_id, title, created_at)
messages(id, session_id, role, content, tool_calls_json, tool_call_id, tokens, created_at)
memories(id, kind, content, source_session_id, source_message_id, created_at, deleted_at)
  -- kind: profile | event | relation
session_summaries(session_id, upto_message_id, summary, created_at)
knowledge_chunks(id, doc_id, ord, text, embedding BLOB)
traces(id, session_id, turn_id, step, kind, payload_json, latency_ms, tokens_in, tokens_out, created_at)
```

记忆写入（v1，宁少不滥）：`profile` 由"模型调用记忆工具 + 用户确认"或显式规则写入；`event` 由摘要阶段产出；用户页面可看/改/删。删除要能被评测验证。

## 5. 数据与微调（在 Harness 与评测之后做）

### 5.1 角色卡维度（character_profile.md）
基础身份 / 语言风格（句长、用词、固定称呼"预言家"）/ 性格 / 与预言家的关系 / 情绪反应表 / 行为规范（何时安抚、追问、拒绝）/ 边界（不知道就承认不知道；不脱角色；不编设定）。
**先写角色卡，再写数据；角色卡同时是线上 system prompt 与评测判分依据。**

### 5.2 数据构成（目标 600 条，允许 300–800）

| 类别 | 条数 | 目的 |
|---|---|---|
| A 基础角色/称呼/日常 | 200 | 语言风格 + 称呼 |
| B 情绪场景（失落/成就/愤怒/久未出现） | 150 | 情绪反应 |
| C 多轮关系（3–6 轮） | 100 | 连续对话不重开 |
| D 破设定/边界/未知设定 | 80 | 不脱角色、不编造 |
| E tool-call 轨迹（含 tools schema 与工具结果回填） | 70 | **保住工具调用能力** |

- 格式：`tokenizer.apply_chat_template(messages, tools=..., enable_thinking=False)`；**只在 assistant token 上算 loss**（TRL 新版有 `assistant_only_loss`，没有就自写 mask）。
- 产出：写角色卡 + 30 条黄金样例 → 更强的教师模型批量合成 → 人工筛选/改写（保留 40–60%）→ 记录来源。
- 切分：train 90% / dev 10%；**评测集 80 条永不进训练**（防泄漏）。
- 版权：不整段搬运游戏台词/语音/立绘；改写与摘要；README 写明非商业。
- **不做**：全参微调、RLHF/DPO、超长上下文训练。

### 5.3 训练配置起点（Qwen3.5-4B，Unsloth 4-bit）

```
LoRA r=16, alpha=32, dropout=0.05
target: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj（DeltaNet 层先不动）
lr=1e-4 cosine, warmup 10%, epochs=2（看 eval 早停）
max_seq_len=1024–2048, bs=1, grad_accum=16, bf16, gradient checkpointing
eval every 50 steps: dev loss + 10 条工具调用抽查 → 选 checkpoint
```

必做小实验（写进 docs/training_log.md）：① r=8 vs 16 vs 32（可只做 2 组）② 加/不加 E 类数据对工具评测的影响。**这就是面试里的"你做过消融"。**

### 5.4 合并 → GGUF → 量化

```bash
# 1) merge（磁盘 ~10GB）
python -c "from peft import AutoPeftModelForCausalLM; m=AutoPeftModelForCausalLM.from_pretrained('out/lora', torch_dtype='bfloat16'); m.merge_and_unload().save_pretrained('out/merged', safe_serialization=True)"
# 2) 转 GGUF（用 llama.cpp 仓库的 convert_hf_to_gguf.py，支持 Qwen3_5）
python convert_hf_to_gguf.py out/merged --outfile out/preserver-4b-f16.gguf --outtype f16
# 3) 量化
llama-quantize out/preserver-4b-f16.gguf out/preserver-4b-q4_k_m.gguf Q4_K_M
```

替代路径：llama.cpp 的 `--lora` / `llama-export-lora` 若能挂 Qwen3.5 混合层就直接省掉 merge（需实测）。

## 6. 评测体系（项目的证据链）

所有评测走同一份 Harness + 固定种子；结果写 `docs/evaluation_report.md`，每条留原始输出 JSONL。

| 评测 | 题量 | 指标 | 评分方式 |
|---|---|---|---|
| 角色表现 | 80（称呼15/情绪15/破设定15/设定边缘15/多轮10/风格10） | 称呼命中率、破设定率、长度分布、人格分(0–2)×4维 | 规则正则 + LLM-judge；抽 20 条人工打分算一致率 |
| 工具调用 | 40（单工具 30 + 多轮 10，温度 0） | 工具选择正确率、参数合法率、端到端成功率、越权拦截率、平均步数 | 预期工具/参数确定性断言 |
| 记忆 | 12 个跨会话脚本场景 | 召回率、删除生效、误记率 | 确定性断言 |
| 性能 | 上述 prompt 各跑 3 次 | TTFT、tok/s、p50/p95、显存峰值、prompt/completion tokens | 脚本统计 |

**四配置对照表（必填）**：`base+极简prompt` / `base+完整角色prompt` / `+LoRA` / `+LoRA+完整prompt`。
judge 用更强模型（本地 Qwen3.5-9B Q4 或云端 API 免费额度），盲测、随机顺序。

## 7. 路线图（6 周核心 + 1–2 周缓冲）

### W0（2–3 天）Day-1 自检——一个不过就先修它
1. `git init`；`.gitignore`（models/ out/ *.gguf）；建 docs/。
2. 下 llama.cpp Windows CUDA release 到 `tools/llama.cpp/`；下 `Qwen3.5-4B-Q4_K_M.gguf` 到 `models/`（国内可 `$env:HF_ENDPOINT='https://hf-mirror.com'`）。
3. 启动：`llama-server.exe -m models\Qwen3.5-4B-Q4_K_M.gguf -c 8192 -ngl 99 --host 127.0.0.1 --port 8080 --jinja`
4. 验收：① `/v1/chat/completions` 带 tools 能返回 tool_calls；② 流式可用；③ 非思考模式生效（`chat_template_kwargs:{"enable_thinking":false}` 或 `--reasoning-budget 0`，以版本为准）；④ 记下 tok/s、TTFT、显存。
5. 不通就换 Qwen3.5-2B，或过时但稳的 Qwen3-4B-Instruct-2507。

### W1 Harness 竖切片
Model Adapter + Prompt Manager + Agent Loop + ToolRegistry + `get_time`/`note_*` + SQLite 消息 + trace + CLI。pytest 用 FakeModel 测全部分支。
**验收**：一句话能触发备忘工具并正常结束；有 trace；`pytest` 全绿。

### W2 角色层 + 记忆 v1
角色卡定稿、上下文预算与裁剪、session 摘要（每 N 轮）、`memories` 读写、跨会话召回。
**验收**：新会话能说出旧会话偏好；删除后不再出现。

### W3 RAG
自写角色笔记 30–80 chunk → bge-small-zh 向量 → sqlite-vec 或 numpy 余弦 → top-k 注入 → 检索评测（recall@k、命中率）。
**验收**：RAG 开关对比能提高设定类问题准确率（或如实记录没提高）。

### W4 评测基建 + 基线数字
冻结 80/40/12 题集；跑 base 两档；出第一版报告表。
**验收**：`python -m eval.run --config ...` 一条命令出表。

### W5 数据 + QLoRA + 量化 + 复测
600 条数据 → Unsloth 训练 → 按 eval 选 checkpoint → merge/GGUF/Q4_K_M → 同一评测复测 → 写 training_log。
**验收**：四配置表整齐；工具调用不退化（或已定位原因并有对策）。

### W6 应用与包装
极简 Web（SSE 流式、工具调用气泡可折叠、记忆页、知识库页）→ README（架构图+评测表+GIF）→ 演示视频 2–3 分钟 → 简历条目。

## 8. Definition of Done（MVP）

- [ ] `start.ps1` 一键：起 llama-server + FastAPI，浏览器可聊
- [ ] 流式输出；工具调用过程可见；超时/错误可见
- [ ] 记忆：跨会话召回、可删、删了真不出现
- [ ] RAG：可增删文档、可检索
- [ ] LoRA 已产出并量化成 GGUF；评测表有四配置真实数字
- [ ] pytest 覆盖核心 loop 分支全绿；评测可一键重跑
- [ ] README + 架构图 + 评测报告 + 演示视频 + 版权声明

## 9. 求职呈现

**简历条目（数字为占位，实测后替换）**
- **Preserver-Agent｜基于 Qwen3.5-4B 的本地化角色智能体**（Python / PyTorch / PEFT / Unsloth / llama.cpp / FastAPI / SQLite / RAG）
  - 自研轻量 Agent Harness（Model Adapter / 上下文预算 / 工具注册与 Schema 校验 / 权限与超时 / 循环上限 / trace），统一模型协议，模型可替换；
  - 基于 LoRA 的角色 SFT（xxx 条自建数据，含 tool-call 轨迹），量化 Q4_K_M 本地推理，TTFT xx ms、xx tok/s、显存 xx GB；
  - 长期记忆 + 角色知识库 RAG；记忆召回 xx%、工具调用成功率 xx%、越权拦截 xx%；
  - 评测体系四配置对照：称呼命中率 xx%→xx%，破设定率 xx%→xx%。

**面试必答题**：为什么不用 prompt 而微调（拿消融表）；LoRA 为何有效、rank 怎么选；微调会不会伤工具调用、你怎么测的；8GB 怎么放下 4B（量化 + 混合架构 KV 小）；上下文超长怎么办；死循环/超时/非法参数怎么办；RAG 的切块/embedding/召回怎么评；为什么自己写而不上 LangGraph；trace 里有哪些字段；如果 LoRA 不如 prompt 你怎么看。

## 10. 风险与兜底

| 风险 | 触发 | 兜底 |
|---|---|---|
| llama.cpp 跑 Qwen3.5-4B GGUF 有坑 | Day-1 不通 | 换 Qwen3.5-2B；或 Qwen3-4B-Instruct-2507 |
| 8GB 训练 OOM | W5 | seq 512、grad accum 加大；换 2B；或 Colab/Kaggle T4 16GB |
| Unsloth Windows 装不上 | W5 | 退 PEFT+TRL+bitsandbytes；或 WSL2；或云端训练 |
| LoRA 伤工具调用 | 复测 | 补 tool 数据、降 rank/epoch 重训一组 |
| 微调收益不明显 | W5 | 如实报告（这本身是结论），重心放 Harness/评测 |
| 时间不够 | 任意 | 砍 UI→CLI；砍 RAG→保留检索说明；**不砍评测** |

## 11. 明确不做（v1）

多 Agent、MCP、语音、情绪状态机、桌面端、多角色、自动反思、全参微调、RLHF。

## 12. 变更记录

- 2026-12 初稿（基于 GPT 方案的本地化修订）。
