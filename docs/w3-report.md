# W3 报告：角色知识库 RAG（2026-12-29）

## 交付物

| 文件 | 职责 |
|---|---|
| \`backend/rag/chunker.py\` | Markdown 按标题分节 + 按句切块（≤450 字） |
| \`backend/rag/knowledge.py\` | \`KnowledgeBase\`：index_text / index_dir / search（dense + 字符 bigram BM25 + RRF）/ build_block |
| \`backend/db/store.py\` | 新表 knowledge_docs / knowledge_chunks + 方法（upsert / add chunk / list / clear / stats） |
| \`backend/core/agent_loop.py\` | 新增 \`knowledge_base\` 参数：回合前检索 → 注入 \`knowledge\` 块 |
| \`backend/cli.py\` | 构建 KnowledgeBase（共享 embedder）、首次自动索引、\`/kb\`、\`/kb reindex\` |
| \`knowledge/\` | 4 个占位示例笔记（profile / 关系 / 世界观 / 术语）+ README 说明 |
| \`tests/test_rag.py\` | 10 个测试（切块、索引、检索、RRF、build_block、AgentLoop 注入） |
| \`eval/knowledge_scenarios.json\` + \`eval/run_rag_eval.py\` | 15 题评测（recall@1/3/5、MRR；dense 对照） |
| \`scripts/w3_smoke.py\` | 真模型端到端：检索块打印 + 回答 |

## 验证

- \`pytest -q\` → **54 passed**（W1 27 + W2 17 + W3 10）
- \`eval/run_rag_eval.py\`：4 文档 / 14 块；**hybrid recall@1 0.733 / recall@3 0.867 / recall@5 1.000 / MRR 0.827**；dense-only 0.867 / 0.933 / 0.933 / 0.906
- 真模型冒烟（Qwen3.5-4B）：
  - "知识库和模型记忆冲突时以哪个为准？" → 检索到「关于本项目中的设定边界」块 → 回答提到"知识库里的优先级高于模型记忆"（包含'知识库' True）
  - "普瑞赛斯会叫用户「主人」吗？" → 检索到「称呼约定」块 → 回答"不会。普瑞赛斯只会称呼你为「预言家」。"

## 踩过的坑

1. \`knowledge/README.md\` 也被索引进语料 → 检索结果混入说明文字；\`index_dir\` 跳过 README
2. RRF 权重试了 dense 1.0 / lex 0.5 → recall@5 掉到 0.933；等权最好，保留等权 + top_k=5
3. 中文 FTS5 分词问题 → 自己实现字符 bigram BM25

## 你需要提供的材料（替换占位笔记）

1. **角色设定笔记**：身份、性格、语言风格、称呼、行为规范、边界（你确认过的）
2. **世界观 / 剧情笔记**：自己转述的摘要，不要复制游戏原文
3. **术语表**：专有名词与解释
4. **常见问答**：10–30 条
5. 格式：\`knowledge/\` 下的 Markdown，\`# 文档标题\` + \`## 小节\`，一节 100–400 字，总量 30–80 块
6. 改完运行 \`/kb reindex\` 或 \`python eval/run_rag_eval.py\` 复测
