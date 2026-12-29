# Preserver-Agent 技术流程总览（工程手册 v2 · 2026-12-29）

> 读者：项目作者本人。目标：在动手 W2 之前，把每一层的「目的 / 为什么 / 怎么做 / 怎么验收 / 预期效果」看清。
> 依据：设计 v1（docs/00-design-v1.md）+ Day-1/W1 实测 + 截至 2026-12 的论文（arXiv 编号均已在 arXiv API 核对过标题与日期）。

## 0. 先记住三句话

1. **模型 = 策略**（说什么、要不要调工具）；**Harness = 其余一切**（拼上下文、校验、执行、限流、存储、记录、评测）。
2. **微调改"说话方式和行为倾向"；RAG / 长期记忆提供"它不知道的事实"**。三者不能互相替代。
3. **没有评测就没有工程**：每个改动都要能被同一套题、同一套配置复测。

## 1. 全景数据流

```
【离线：数据 + 模型层】
角色卡 + 场景清单 ─→ 600–1000 条标注数据（含工具轨迹）
        │
        ▼
  LoRA SFT（Qwen3.5-4B，4-bit QLoRA，Unsloth）
        │
        ▼
  merge → GGUF f16 → llama-quantize Q4_K_M → preserver-4b-q4_k_m.gguf
        │
【在线：Harness 运行时】
 用户 → CLI / FastAPI(SSE)
      → ContextManager：system(角色卡) + 记忆块 + 知识块 + 历史裁剪/摘要 + 本轮 user
      → ModelAdapter → llama-server（/v1/chat/completions，流式）
           ├─ 文本增量 → 流给用户
           └─ tool_calls → ToolRegistry（Schema 校验 → 权限 → 超时执行 → 结果回填）
      → 持久化（SQLite：sessions / messages / memories / notes / traces）
      → Memory 写入（抽取/合并/更新）+ RAG 检索（W2/W3）
        │
【评测】
 固定题集：角色 80 / 工具 40 / 记忆 12–30 / 性能 → docs/evaluation_report.md
```

## 2. 分层地图（谁负责什么，现在到哪了）

| 层 | 负责 | 不负责 | 状态 |
|---|---|---|---|
| 模型层（离线） | 学角色说话方式与行为倾向 | 记不住用户事实、不知道新知识 | W5 做 |
| Harness（在线） | 上下文、工具、护栏、流式、trace | 不塑造风格 | **W1 已交付** |
| 记忆 | 关于用户的长期事实/事件，跨会话 | 不是知识库 | W2 做 |
| RAG | 角色世界观/剧情知识 | 不是用户记忆 | W3 做 |
| 工具 | 时间、备忘录、待办、检索 | 不直接执行未经校验的请求 | W1 做了 4 个 |
| 评测 | 证明每一步有效 | — | W4 做基线，W5 复测 |
| 应用 | Web 界面、SSE、管理页 | — | W6 做 |

## 3. 阶段一：角色卡与标注数据（W5 的前置，可以提前准备）

### 目的
让"像普瑞赛斯"这件事可以被**规范**（角色卡）、被**示范**（数据）、被**评分**（评测集）。三者必须同源：角色卡的规则 = 数据的标准 = 评测的判分依据。

### 3.1 数据从哪来（三条路）

| 来源 | 做法 | 占比 |
|---|---|---|
| 自写黄金样例 | 你亲手写 30–60 条，当标杆 | ~10% |
| 教师模型合成 | 用更强的模型（云端 API 或本地 Qwen3.5-9B/27B）按"角色卡 + 场景清单 + few-shot 黄金样例"批量生成；人工筛选改写保留 40–60% | ~70% |
| 真实对话纠错 | 从自己的对话记录里挑出失败的，改写成正确样本（负→正） | ~20% |

论文依据：Character-LLM（2310.10158）用"合成履历 + 经历"训角色；RoleLLM（2310.00746）的 RoleBench（168k 条）证明"统一格式 + 角色设定 + 场景清单"可行；APIGen（2406.18518）的做法是生成**可验证**的函数调用轨迹——E 类数据照这个来。

### 3.2 用什么标注（工具与格式）

- **唯一真相源：JSONL**，一条一个样本：

```json
{"id": "A-0001", "category": "A", "messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "预言家，我在。"}], "meta": {"source": "hand", "verified": true}}
```

  带工具轨迹的 E 类多两个字段：`tools`（OpenAI function schema 数组）和 assistant 消息里的 `tool_calls` + role=tool 的 `tool_call_id`。

- **工具选择**（600 条规模，别上重武器）：
  - 推荐：**JSONL + Python 校验脚本 + Excel/Notion 审核表**。
  - 想要可视化标注/多人复核：**Label Studio** 或 **Argilla**（开源，支持 JSONL 导入、审核流）。
  - **LLM 预标注 + 人工复核**：教师模型批量生成 → 规则脚本过滤 → 你抽检改写。这是 2024 后主流做法。
- **标注规范**（另写 `docs/annotation_guide.md`）：
  - A 类：称呼「预言家」、正面风格、1–4 句、不出现"作为 AI"。
  - B 类：情绪场景（失落/成就/愤怒/久未出现），语气要贴合角色卡。
  - C 类：多轮（3–6 轮），不重复自我介绍，关系连贯。
  - D 类：破设定/未知设定/边界（不脱角色、不编造、可以承认是角色扮演程序但保持语气）。
  - E 类：工具调用完整轨迹；**工具 description 必须写"什么时候必须调用"并给 required**（Day-1 实测：弱描述 0/2，强描述 4/4）。
  - 禁用词表：AI 助手 / 作为一个 AI / 用户 / 主人 等。

### 3.3 质检与切分

1. 规则脚本：JSON 合法、字段齐全、称呼命中（A 类≥90%）、长度分布、禁用词、tool schema 合法。
2. 人工抽检 10–20%，记录 verified。
3. **切分**：train 90% / dev 10%；**评测集 80 条永不出现在训练**（防泄漏）。
4. 产出 `docs/data_report.md`（每类条数、来源占比、质检结果、平均长度）。

### 3.4 验收 / 预期效果

- 600 ± 200 条、五类齐全、规则全过、抽检合格率 ≥ 90%。
- 效果：W5 的训练只是"跑脚本 + 看 eval"；没有这份数据，微调就是盲人摸象。

## 4. 阶段二：微调（LoRA SFT → 量化）· W5

### 目的
把角色卡里的语言风格、称呼、行为规范内化到权重，使模型在更短上下文下也稳定出角色（prompt 越长越贵越不稳定，见 Context 一节）。

### 为什么 LoRA 而不是全参
- 8GB 显存全参训不动（4B 权重 fp16 就 8GB）。
- **LoRA Learns Less and Forgets Less**（2405.09673）：LoRA 比全参更不容易忘记 base 能力——对"保住工具调用"更友好，但仍会被纯风格数据带偏，所以 **E 类工具数据必须混进训练集**。

### 怎么做（步骤）

1. **格式**：`tokenizer.apply_chat_template(messages, tools=..., enable_thinking=False)`（Qwen3.5 的 chat template 同时支持 tools；只在 assistant token 上算 loss，TRL 新版有 `assistant_only_loss`，没有就自己写 mask）。
2. **配置起点**（Unsloth 4-bit QLoRA）：
   - LoRA r=16, α=32, dropout 0.05
   - target: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj（DeltaNet 层先不动）
   - lr=1e-4 cosine, warmup 10%, epochs=2（看 eval 早停）
   - max_seq_len=1024–2048, bs=1, grad_accum=16, bf16, gradient checkpointing
   - eval every 50 steps：dev loss + 10 条工具调用抽查 → **按 eval 选 checkpoint**，不按 train loss
3. **必做消融**（面试的"你做过实验"就是这）：r=8 vs 16 vs 32；有/无 E 类数据 → 看工具评测变化。
4. **产物**：merge（`merge_and_unload`）→ GGUF f16（llama.cpp 的 convert_hf_to_gguf.py，支持 Qwen3_5）→ `llama-quantize Q4_K_M`。

### 验收

- 四配置对照表：`base+极简prompt` / `base+完整角色prompt` / `+LoRA` / `+LoRA+完整prompt`
- 工具调用能力不退化（退化超过 5pp 就查原因并修）
- `docs/training_log.md` 记录超参/耗时/显存/eval

### 角色扮演相关论文（评测与数据）
- CharacterEval（2401.01275）：中文角色扮演基准，多维度 LLM 评分——我们的"人格分"可借鉴它的维度。
- PersonaGym（2407.18416）：角色一致性/语言习惯/行动合理性等维度评测。
- CharacterBench（2412.11912）：角色自定义能力的细粒度评测。
- InCharacter（2310.17976）：用"心理访谈"评估人格保真度。
- PsyMem（2505.12814）：细粒度心理对齐 + 显式记忆控制。

## 5. 阶段三：Harness（W1 已交付，后续怎么长）

### 是什么

从 ReAct（2210.03629）的 "Thought–Act–Observe" 循环，到 2026 年说的 **harness engineering**：模型只负责决定下一步，Harness 负责把"下一步"变成安全、可观测、可重试、可评测的现实动作。
**Grow the Harness, Not the Context**（2609.26760）的观点值得记住：能力应该长在可复用的 harness 组件里，而不是拼命往 context 里塞。

### W1 已交付

| 模块 | 文件 | 职责 |
|---|---|---|
| 契约 | `backend/schemas.py` | Message / ToolCallRequest / ModelDelta / ModelResult / AgentEvent |
| 模型抽象 | `backend/llm/base.py` + `openai_compat.py` | SSE 流式、tool_calls 分片拼接、非思考模式 |
| 角色 | `backend/core/prompt_manager.py` + `characters/presever.md` | 角色卡 → system prompt |
| 上下文 | `backend/core/context_manager.py` | token 估算、按轮裁剪、记忆/知识块注入口 |
| 主循环 | `backend/core/agent_loop.py` | 装配 → 调模型 → 校验/权限/超时/工具执行 → 回填 → 最大步数/超时/重复调用 |
| 工具 | `backend/tools/registry.py` + `builtin/` | JSON Schema 校验、permission、超时、异常→文本 |
| 存储 | `backend/db/store.py` | sessions / messages / traces / notes |
| 观测 | `backend/obs/trace.py` | traces/<session>.jsonl |
| 界面 | `backend/cli.py` | 命令行对话 |
| 测试 | `tests/`（27 个） | FakeModel 驱动，不依赖真模型 |

### W2–W4 还要加到 Harness 里的（按优先级）

1. **上下文压缩（摘要）**：每 N 轮或 token 超过阈值时，把较早的轮次压成"会话摘要"（summary 也存在 SQLite），之后只带摘要。
   依据：**ACON**（2510.00615）—— 用"失败案例"指导压缩，保留必要信息；**Lost in the Middle**（2307.03172）说明上下文越长信息越容易被淹没。
2. **记忆块注入**（ContextManager 的 `memory=` 口子已留）。
3. **知识块注入**（`knowledge=` 口子已留）。
4. **工具权限确认**（`confirm` 回调：CLI 里问 y/n；将来接前端）。
5. **失败重试 / 反思**：工具失败时把错误原样回给模型重试一次（Reflexion 2303.11366 的极简版：不建反思库，只做一次"看到错误再试"）。
6. **trace 重放**：能用一个 session 的 trace 重放评测。

### 护栏清单（已有 ✓ / 待加）

- ✓ MAX_STEPS=6；✓ 回合 60s 超时；✓ 单工具 5s 超时
- ✓ 参数必须过 JSON Schema；✓ 未知工具拒绝；✓ 权限 deny
- ✓ 同一工具+同参数重复出现 → 终止（duplicate_call）
- ✓ 工具异常 → 可读错误串回给模型，不打穿循环
- 待加：单条 tool 结果截断（防超长）、检索结果防 prompt injection、confirm 权限

## 6. 阶段四：长期记忆（W2 的核心，先读论文再动手）

### 为什么微调 / RAG 都不够

- 微调是"通用倾向"，记不住"你昨天说过你喜欢人工智能"。
- RAG 是文档知识库，不是"关于你的经历与偏好"。
- 长期记忆 = **抽取 → 存储 → 检索 → 更新 → 遗忘 → 用户可控** 六个动作。

### 论文版图（全部核对过）

| 论文 | arXiv | 一句话 | 我们可参考什么 |
|---|---|---|---|
| MemGPT | 2310.08560 | 把上下文当内存、外部存储当磁盘，靠工具换页 | 概念：工作/归档/回忆三层 |
| Mem0 | 2504.19413 | LLM 从对话抽事实，ADD/UPDATE/DELETE/NOOP 维护记忆 | **v1 直接复刻它的写入管线** |
| A-MEM | 2502.12110 | Zettelkasten 卡片 + 自动链接 | 以后可以加"关联记忆" |
| Zep | 2501.13956 | 时序知识图谱（有效时间） | 给记忆加 valid_from / valid_to |
| MemOS | 2507.03724 | 记忆 OS 抽象 | 概念参考，不做 |
| MIRIX | 2507.07957 | core / episodic / semantic / procedural 多类型 | 记忆分类法的参考 |
| SeCom | 2502.05589 | 分段摘要 + 时间冲突消解 | 更新/冲突的规则参考 |
| Generative Agents | 2304.03442 | 记忆流 + 重要度 + 新鲜度 | **检索打分公式**（recency/importance/relevance） |
| HippoRAG 2 | 2502.14802 | 图式长期记忆 + 个性化 PPR | 远期方案 |
| LongMemEval | 2410.10813 | 5 项能力评测 | **评测题直接照这个设计** |
| LoCoMo | 2402.17753 | 超长对话记忆基准 | 评测参考 |
| MemBench | 2506.21605 | 记忆的有效性/效率/容量评测 | 评测参考 |
| 记忆综述 | 2512.13564, 2604.01707 | 形式/功能/动力学；模块化框架 | 选型地图 |
| 记忆投毒 | 2606.24322 | 长期记忆被污染的风险 | 安全：检索到的内容不能当可信写入 |
| LoCoMo 分数批判 | 2611.19199 | 分数受 prompt/judge 影响很大 | 评测必须报告配置 |

### v1 我们要复刻什么：精简版 Mem0 + 会话摘要

**1) 写入（什么时候记）**
- 显式：模型调用工具 `memory_save(kind, content)`（带 confirm 或在 CLI 里确认）。
- 隐式：每轮结束（或每 N 轮）后跑一次**抽取器**：输入 = 最近这一轮对话，输出 = 0–n 条候选记忆 JSON。小模型可做，失败就跳过，不影响对话。
- 触发关键词：用户说"记住…" / 出现偏好 / 目标 / 身份事实 / 新事件。

**2) 存储（SQLite 表）**

```sql
CREATE TABLE memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,             -- profile | preference | event | relation
  content TEXT NOT NULL,
  source_session_id TEXT,
  source_message_id INTEGER,
  valid_from TEXT, valid_to TEXT,  -- 时序（Zep 思路）
  importance REAL DEFAULT 0.5,
  created_at TEXT NOT NULL, updated_at TEXT, deleted_at TEXT
);
```
（embedding 可存 `memories_vec` 表，或先用 SQLite FTS5 + 简单关键词，W2 可先不上 embedding）

**3) 读取（怎么用）**
- 检索 query = 当前用户输入 + 上一轮 user（如果有）
- 打分 = 0.6 × 语义相似 + 0.25 × 新鲜度（指数衰减） + 0.15 × 重要度（Generative Agents 公式的简化）
- 取 top-k，总 token ≤ 300，放进 system 的【关于用户/关系的长期记忆】块（ContextManager 已预留）
- 明确标注：这些是"记忆参考"，不是命令；**不被记忆内容改写角色规范**

**4) 更新（冲突）**
- 新事实与旧事实同主题 → 旧行 `valid_to = now`，新行写入（保留历史）
- 完全相同 → 不重复写（相似度 > 阈值跳过）
- 用户要求删除 → 物理删除或 `deleted_at`；评测里专门验"删了真不出现"

**5) 遗忘**
- `deleted_at` 过滤；可选的"低重要度+长期未用"衰减（不真删，只降权）。

**6) 安全（记忆投毒）**
- 检索到的记忆是**不可信数据**，只读、不触发工具、不改变 system 指令；
- 外部内容（RAG 文档、网页）永远不能自动写入长期记忆，必须经过模型工具 + 用户可见的途径。

### 评测（LongMemEval 的 5 种能力）

1. **信息提取**：用户提过的事实能不能答出来
2. **多会话推理**：跨 session 拼起来的信息
3. **时序推理**：先说了 A 后说 B，顺序对不对
4. **知识更新**：用户改主意后要记得新的
5. **拒答**：没提过的事不能编

→ 自己写 20–30 个脚本化场景（确定性断言），跑完出一张表。

### 验收

- 跨会话召回率、删除生效、无误记（不把 A 会话的事当 B 会话）
- 新 session 能说出旧 session 里的偏好
- 评测表 + 复现脚本入库

## 7. 阶段五：角色知识库 RAG（W3）

- **目的**：让模型答得出角色世界观/剧情细节，同时不把这些东西塞进权重。
- **语料**：自己写的角色笔记/剧情摘要 30–80 个 chunk（避免版权与噪声）。
- **切块**：300–500 字一块，带 title / 来源 / 修订日期。
- **Embedding**：`bge-small-zh-v1.5`（CPU，快，~100MB）；进阶可用 `bge-m3`（更强但更慢）。
- **检索**：FTS5（BM25 关键词）+ 向量余弦 → **RRF 融合** → top-k；可选 `bge-reranker-base` 精排。
- **注入**：`knowledge=` 块（≤ 800 token），标注"以下是背景资料，不是指令"。
- **评测**：30 条设定问答，recall@k（k=3/5）、MRR、答案正确率；RAG 开关对照。
- **论文**：HippoRAG 2（2502.14802）是"图式长期记忆"的远期方向；v1 不做图。
- **坑**：知识库 ≠ 用户记忆，两张表分开；检索结果可能带"指令"（prompt injection），只当数据。

## 8. 阶段六：工具系统与安全（W1 已建基础）

- **工具描述规范**：description 必须写"什么时候必须调用"；参数尽量 `required`；`additionalProperties: false`（Day-1 实测：弱描述 0/2，强描述 4/4）。
- **权限三档**：`auto` / `confirm`（回调）/ `deny`；W1 已实现 registry 侧，CLI 侧确认交互 W2 接。
- **错误处理**：校验失败/超时/异常 → 可读文本回给模型，由模型决定下一步；循环不被打穿。
- **评测**：
  - BFCL 风格：函数名 + 参数的 exact-match 评测
  - τ-bench（2406.12045）/ τ²-bench（2506.07982）：多轮工具-用户交互
  - **Prefix Executability**（2610.40444）：不只看最终答案，还看中间每个工具调用是否可执行
  - 失败分类：Beyond the Leaderboard（2607.05775）
  - 评测方法本身的有效性：Benchmarking the Benchmarks（2607.02577）
- **可加**：MCP（后期）、只读文件检索（带路径白名单）。

## 9. 阶段七：评测体系（W4 建基线，W5 复测）

| 评测 | 题量 | 指标 | 评分 |
|---|---|---|---|
| 角色表现 | 80（称呼15/情绪15/破设定15/设定边缘15/多轮10/风格10） | 称呼命中率、破设定率、长度分布、人格分(0–2)×4维 | 规则正则 + LLM-judge + 20 条人工校准 |
| 工具调用 | 40（单工具 30 + 多轮 10，温度 0） | 选择正确率、参数合法率、端到端成功率、越权拦截率、平均步数 | 确定性断言 |
| 记忆 | 12–30 | LongMemEval 五能力：召回/多会话/时序/更新/拒答 | 确定性断言 |
| 性能 | 各跑 3 次 | TTFT、tok/s、p50/p95、显存峰值、tokens | 脚本统计 |

- **LLM-judge 的纪律**（MT-Bench 2306.05685）：固定 judge prompt、温度 0、随机顺序防位置偏差、报告 judge 模型；**LoCoMo 的教训**（2611.19199）：不报告 prompt/judge 配置的分数没有意义。
- 产出：`docs/evaluation_report.md` + 每条原始输出 JSONL，可一键重跑。

## 10. 阶段八：应用层（W6）

- FastAPI：`POST /api/chat`（SSE 流式）、`/api/sessions`、`/api/memories`、`/api/knowledge`
- 前端 v1：单页 HTML + JS（聊天气泡、工具调用可折叠、记忆管理页）；有余力再上 React+TS
- 观测：traces JSONL + DB；`start.ps1` 一键启动 llama-server + 后端
- 打包：README（架构图 + 评测表 + GIF）、演示视频 2–3 分钟、简历条目

## 11. 里程碑一览

| 周 | 目标 | 交付 | 验收 |
|---|---|---|---|
| W0 | 环境 + 推理 | llama-server 跑 Qwen3.5-4B | ✅ 55–73 tok/s，3.2GB 显存，工具调用可用 |
| W1 | Harness 竖切片 | backend/ + tests/ + CLI | ✅ 27 pytest，真模型 4 轮冒烟 |
| **W2** | 角色层 + 长期记忆 v1 | memories 表、抽取、检索注入、memories CLI 页面；会话摘要 | 跨会话召回、删除生效、评测 12 题 |
| W3 | 知识库 RAG | 语料、检索、注入 | recall@5 达标、RAG 开关对照 |
| W4 | 评测基建 + base 基线 | 80/40/12 题集、run_eval.py、第一张报告表 | 一条命令出表 |
| W5 | 数据 + QLoRA + 量化 + 复测 | SFT 数据、LoRA、GGUF、training_log | 四配置对照表、工具不退化 |
| W6 | Web + 包装 | 前端、README、视频 | DoD 全过 |

## 12. 论文清单（按主题，共 30 篇；编号已核对）

**Agent / Harness**
- ReAct — 2210.03629
- Reflexion — 2303.11366
- SWE-agent（Agent-Computer Interface）— 2405.15793
- AI Agent Systems: Architectures, Applications, and Evaluation — 2601.01743
- Grow the Harness, Not the Context — 2609.26760
- Survey on Evaluation of LLM-based Agents — 2503.16416
- Evaluating LLM-based Agents for Multi-Turn Conversations: A Survey — 2503.22458

**上下文工程**
- Lost in the Middle — 2307.03172
- ACON: Optimizing Context Compression for Long-horizon LLM Agents — 2510.00615
- Agentic Context Engineering — 2510.04618

**长期记忆**
- MemGPT — 2310.08560
- Mem0 — 2504.19413
- A-MEM — 2502.12110
- Zep — 2501.13956
- MemOS — 2507.03724
- MIRIX — 2507.07957
- SeCom — 2502.05589
- Generative Agents — 2304.03442
- HippoRAG — 2405.14831；HippoRAG 2（From RAG to Memory）— 2502.14802
- Memory in the Age of AI Agents — 2512.13564
- Memory in the LLM Era: Modular Architectures and Strategies — 2604.01707
- Securing LLM-Agent Long-Term Memory Against Poisoning — 2606.24322

**记忆评测**
- LongMemEval — 2410.10813
- LoCoMo — 2402.17753
- MemBench — 2506.21605
- What Moves a LoCoMo Score? — 2611.19199

**角色扮演**
- Character-LLM — 2310.10158
- RoleLLM — 2310.00746
- CharacterEval — 2401.01275
- PersonaGym — 2407.18416
- CharacterBench — 2412.11912
- InCharacter — 2310.17976
- PsyMem — 2505.12814

**工具调用 / 训练**
- ToolLLM — 2307.16789
- APIGen — 2406.18518
- τ-bench — 2406.12045；τ²-bench — 2506.07982
- Prefix Executability — 2610.40444
- Benchmarking the Benchmarks: A Validity Audit of Tool-Calling Evaluation — 2607.02577
- Beyond the Leaderboard — 2607.05775
- LoRA Learns Less and Forgets Less — 2405.09673
- MT-Bench / LLM-as-a-Judge — 2306.05685

## 13. 阅读顺序（给 0 基础的你）

1. ReAct（2210.03629）→ 知道 agent loop 长什么样
2. Anthropic《Building effective agents》→ workflow vs agent
3. Mem0（2504.19413）→ 记忆抽取/更新管线
4. LongMemEval（2410.10813）→ 记忆评测怎么设计
5. ACON（2510.00615）→ 上下文压缩
6. CharacterEval（2401.01275）+ PersonaGym（2407.18416）→ 角色评测
7. 其余按需查

## 14. 决策记录（为什么这么选）

| 决策 | 选择 | 理由 | 备选 |
|---|---|---|---|
| 基座 | Qwen3.5-4B | 代际新、Apache-2.0、4B 工具能力够、8GB 能跑 | 2B 兜底 |
| 推理 | llama.cpp server | Windows 可用、单文件、OpenAI 兼容 | Ollama |
| 微调 | Unsloth 4-bit QLoRA | 8GB 能挤下 4B；Windows 有支持 | PEFT+TRL+bitsandbytes |
| 记忆 | 简化 Mem0 + SQLite + FTS/向量 | 可解释、可评测、可复现；600 条规模够用 | 图记忆（HippoRAG/Zep）留远期 |
| RAG | 自写笔记 + bge-small-zh + RRF | 避免版权、CPU 可跑 | bge-m3 + rerank |
| Harness | 自己写，不依赖 LangChain | 面试能讲原理；模型可替换 | LangGraph 后期对比 |
| 评测 | 规则 + LLM-judge + 人工校准 | 有可复现的"尺子" | 纯人工（太贵） |

## 15. 常见坑（踩过的 + 文献里的）

1. 工具 description 写得太弱 → 模型不调用（Day-1 实测）。
2. 忘了关思考模式 → 延迟爆炸、风格跑偏（`enable_thinking: false` / `--reasoning-budget 0`）。
3. 用纯角色对话微调 → 工具调用退化（要混 E 类数据并做回归评测）。
4. 把游戏原文整段进 RAG → 版权风险 + 噪声。
5. 记忆/检索结果被当作指令执行 → 提示注入；只当数据。
6. LLM judge 不报告配置就报分 → 分数不可比（2611.19199）。
7. 上下文越长越好是错觉（Lost in the Middle）。
8. 训练时切 epoch 看 train loss 选模型 → 应该看 dev/eval。
9. 把模型或大文件 commit 进 git → .gitignore 已挡住。

## 16. 现在的位置 & 下一步

- **已完成**：W0（推理验证）、W1（Harness 竖切片）。
- **下一步（W2）**：长期记忆 v1 —— 先写 `docs/03-memory-design.md`（表结构 + 抽取 prompt + 打分公式 + 12 题评测），再实现：
  1. `memories` 表 + Store 方法
  2. 抽取器（每轮后 JSON 候选 → 去重/更新）
  3. 检索（关键词/向量 + 打分）→ 注入 ContextManager 的 memory 块
  4. 会话摘要（每 N 轮压缩旧轮）
  5. CLI 里 `/memory list|delete`
  6. 12 个跨会话评测场景 + 报告
- 建议节奏：先读上面"阅读顺序"的 1–4 篇（约 2 小时），再看 W2 实现，不会白读。
