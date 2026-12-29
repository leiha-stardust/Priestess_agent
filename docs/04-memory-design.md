# 长期记忆设计（W2）

> 目标：跨会话记住「关于用户的事实/偏好/事件/约定」，能检索、能更新、能删除、能评测。
> 参考：Mem0（2504.19413）的抽取-更新管线简化版；LongMemEval（2410.10813）的五项能力评测；Generative Agents（2304.03442）的 recency/importance/relevance 打分。

## 1. 数据模型（SQLite）

\`\`\`sql
memories(id, kind, content, source_session_id, source_message_id,
         importance, embedding BLOB, valid_from, valid_to, created_at, updated_at, deleted_at)
session_summaries(session_id PK, content, upto_message_id, created_at, updated_at)
\`\`\`

- kind：profile（身份）/ preference（喜好）/ event（计划、事件）/ relation（称呼、关系约定）
- **active 记忆** = \`valid_to IS NULL AND deleted_at IS NULL\`
- 更新不覆盖：旧行写 \`valid_to\`（保留历史，Zep 的时序思路）；删除写 \`deleted_at\`（软删）
- embedding：bge-small-zh-v1.5，512 维 float32 的 bytes

## 2. 写入管线（每轮回答结束后）

1. **抽取**（MemoryExtractor，temperature 0.1）：
   - 只把**用户的话**给模型（助手的话会把事实带偏——实测「小明」被写成「助手称呼用户为小明」）
   - 输出 \`{"memories":[{"kind","content","importance"}]}\`；疑问句/请求不抽
   - 提示词必须简单 + few-shot（复杂规则会让 4B 返回空数组）
2. **入库规则**（apply_candidates）：
   - 跨 kind 找最相似的活跃记忆（同一件事可能被标成 preference 或 event）
   - sim ≥ 0.90 → 重复，跳过
   - 0.60 ≤ sim < 0.90 → 让模型判定「新信息是否取代旧记忆」（few-shot 的 YES/NO 提示词）：
     - YES → 旧记忆 close（valid_to=now）→ 插入新记忆（action=supersede）
     - NO → 视为补充，直接新增
   - sim < 0.60 → 新增

阈值标定（bge-small-zh-v1.5 实测）：
| 对 | sim |
|---|---|
| 用户喜欢喝拿铁 / 用户喜欢喝拿铁咖啡（近似重复） | 0.925 |
| 用户上周买了机械键盘 / 用户昨天退掉了机械键盘 | 0.770 |
| 用户最近在准备考研 / 用户想考计算机方向的研究生（补充） | 0.779 |
| 用户住在北京 / 用户搬到上海 | 0.677–0.689 |
| 用户想找 Agent 开发工作 / 用户决定去读研 | 0.608 |
| 无关（拿铁 / 猫毛过敏） | 0.35–0.53 |

→ 相似度只能当**候选**，不能单独判定「取代」；所以加了 LLM 裁决（YES/NO）。

## 3. 读取/注入

- query 变体：原文按 \`？?。！!；;\\n\` 拆句；每句加前缀 \`用户：\`（与记忆句式对齐）；再加整句
  - 实测：「我叫什么？我喜欢喝什么咖啡？」直接算只有 0.44，拆句后 0.649 / 0.503
- 相似度：每条记忆取 max(与各变体的余弦)
- 过滤：sim ≥ 0.50（低于阈值的不要，宁可空）
- 打分：\`score = 0.6·sim + 0.25·exp(-age_days/14) + 0.15·importance\`，取 top 5
- 注入：\`- [kind] content\` 拼成块，截断到 220 token，放进 system 的【关于用户 / 关系的长期记忆】
- 空记忆不注入（模型看不到就是不知道）

## 4. 会话摘要（替代被裁掉的老历史）

- 触发：会话消息数 ≥ 24；取「上次摘要之后、去掉最近 8 条」的消息（至少 8 条）去摘要
- 摘要 prompt：保留用户的事实/偏好/目标/约定 + 未完成事项，≤200 字
- 存储：\`session_summaries(session_id, content, upto_message_id)\`
- 上下文：\`list_messages(session_id, after_id=upto_message_id)\` + 摘要块【此前对话的摘要】

## 5. 接入 AgentLoop

\`\`\`
build 上下文前：memory_block = memory_manager.build_block(user_input)
               summary, upto = store.get_summary(session_id)
turn 结束后（reason == stop）：
   memory_manager.remember_turn(user_text, assistant_text, source_message_id)
   summarizer.maybe_summarize(session_id)
\`\`\`

- 两者都 try/except 包住：记忆/摘要失败不影响对话
- CLI：\`/memory\` 查看活跃记忆，\`/memory del <id>\` 删除；\`--no-memory\` 关闭

## 6. 评测（eval/memory_scenarios.json，12 场景）

按 LongMemEval 五能力：信息提取 3、多会话 2、时序 2、知识更新 3、拒答 2。
断言：active_contains / closed_contains / recall_empty（确定性）。
运行：\`python eval/run_memory_eval.py\`（需要 llama-server），产出 \`docs/04-memory-eval-report.md\`。
当前：**12/12**。

## 7. 已知限制 / 下一步

- 召回靠向量阈值（0.50）——是启发式，规模大了要换重排（bge-reranker）或混合检索（FTS5）
- 抽取每轮多一次模型调用（约 0.5–1s）
- 只有「显式删除/CLI 删除」，还没有「用户说忘掉它」的自然语言删除（提示词里保留了 op=delete 支持）
- 长期不用的记忆没有衰减（recency 只影响排序）
- 没有防记忆投毒（检索到的内容只读、不写入，已定原则）
