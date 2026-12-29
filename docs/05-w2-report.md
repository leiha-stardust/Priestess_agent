# W2 报告：角色层 + 长期记忆 v1（2026-12-29）

## 交付物

| 文件 | 职责 |
|---|---|
| \`backend/memory/embedder.py\` | \`BgeSmallZhEmbedder\`（transformers 直接加载 bge-small-zh-v1.5，CLS+归一化）；\`HashingEmbedder\`（测试用） |
| \`backend/memory/extractor.py\` | \`MemoryExtractor\`：抽取 prompt（few-shot，只给用户的话）+ \`adjudicate\`（是否取代旧记忆，YES/NO） |
| \`backend/memory/manager.py\` | \`MemoryManager\`：apply_candidates（去重/裁决/取代）、recall（query 变体 + 打分）、build_block |
| \`backend/core/summarizer.py\` | \`SessionSummarizer\`：把较早消息压成摘要（trigger 24 / keep 8 / max 400 字） |
| \`backend/core/context_manager.py\` | 新增 \`summary\` 参数与【此前对话的摘要】注入 |
| \`backend/core/agent_loop.py\` | 回合前召回注入 memory、回合后抽取 + 摘要 |
| \`backend/db/store.py\` | 新增 memories / session_summaries 表与 CRUD；messages 带 id；\`list_messages(after_id)\` |
| \`backend/cli.py\` | 接入记忆（抽取适配器 temp 0.1）、\`/memory\`、\`/memory del <id>\`、\`--no-memory\` |
| \`tests/test_memory.py\` (15) | 去重、取代（规则 + judge YES/NO）、删除、召回阈值、注入、摘要过滤 |
| \`tests/test_summarizer.py\` (3) | 摘要触发、保留最近 8 条、上下文注入 |
| \`eval/memory_scenarios.json\` + \`eval/run_memory_eval.py\` | 12 场景（LongMemEval 五能力）+ 报告 |
| \`scripts/w2_smoke.py\` | 真模型端到端：跨会话召回 + 改口更新 + 删除后不再出现 |

## 验证

- \`pytest -q\` → **44 passed**（W1 的 27 + W2 新增 17）
- \`eval/run_memory_eval.py\` → **12/12 PASS**（报告：docs/04-memory-eval-report.md）
- 真模型冒烟（Qwen3.5-4B + bge-small-zh-v1.5）：
  - session A："你好，我叫小明，是人工智能专业的大四学生。我喜欢喝拿铁。" → 记忆：用户名叫小明 / 大四人工智能 / 喜欢拿铁
  - session A 改口："我改喝美式了，不喝拿铁了。" → 拿铁记忆 closed，新增「用户改喝美式，不喝拿铁了」
  - session B（新会话）："我叫什么？我喜欢喝什么咖啡？" → **"你叫小明。你改喝美式了，不再喜欢拿铁。"**（包含小明/美式 = True/True）
  - 删除全部活跃记忆后，session C 不再说出小明/美式

## 调试记录（踩过的坑）

1. 原抽取提示词太长（含 op/update/existing）→ 4B 经常返回 \`{"memories":[]}\`；简化 + few-shot 后 6/6
2. 把助手回复一起给抽取器 → 把「小明」写成「助手称呼用户为小明」；只给用户的话后修正
3. 相似度 0.68 直接判取代 → 把「考研 → 考计算机研究生」这种补充也当取代；改为阈值 0.60 触发 LLM 裁决，裁决提示词加 few-shot
4. 候选只在同 kind 里找 → profile vs event 不同类漏判；改为跨 kind 比较
5. 问句「我叫什么？我喜欢喝什么咖啡？」组合后相似度降到 0.44 → 拆句 + 用户：前缀后 0.649 / 0.503
6. 阈值标定：重复 0.90、候选 0.60、召回 0.50（bge-small-zh-v1.5 实测见 04-memory-design.md）
7. 询问句被抽成事实（「我叫什么？…」抽出「用户称呼助手为…」）→ 提示词加「疑问句/请求不是事实」

## 已知限制

- 召回阈值启发式；无重排
- 每轮多 1 次抽取（+0～1 次裁决）模型调用
- 长期未用记忆只有排序衰减，没有真正遗忘
- 自然语言「忘掉 X」依赖抽取输出 op=delete，尚未评测
