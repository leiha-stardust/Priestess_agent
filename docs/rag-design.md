# 角色知识库 RAG 设计（W3）

## 目标
让模型答得出角色世界观/设定细节，而不把这些塞进权重；与「关于用户的长期记忆」（W2）分开。

## 数据表（SQLite）

\`\`\`sql
knowledge_docs(id, doc_key UNIQUE, title, source, created_at, updated_at)
knowledge_chunks(id, doc_id, ord, heading, text, embedding BLOB, created_at)
\`\`\`

## 管线

1. **语料**：\`knowledge/*.md\`（README.md 跳过）。文件用 \`# 标题\`（文档标题）+ \`## 小节\` 组织。当前是 4 个占位示例笔记（14 个块）——等你用真实设定替换。
2. **切块**（\`backend/rag/chunker.py\`）：按 Markdown 标题分节；节内正文按句（。！？；\n）打包，每块 ≤ 450 字。
3. **Embedding**：复用 W2 的 \`BgeSmallZhEmbedder\`（bge-small-zh-v1.5，CPU，懒加载）；向量以 float32 bytes 存 \`knowledge_chunks.embedding\`。
4. **检索**（\`backend/rag/knowledge.py\`，\`KnowledgeBase.search\`）：
   - dense：query 向量与块向量余弦 → 排名
   - lexical：把「标题 + 正文」切成**字符 bigram** 当词项，BM25(k1=1.5, b=0.75) → 排名
     （中文没有空格分词，SQLite FTS5 的 unicode61 对中文无效、trigram 要求 ≥3 字，所以自己实现 bigram BM25）
   - 融合：RRF \`score = 1/(60+rank_dense) + 1/(60+rank_lex)\`（等权），取 top_k=5
5. **注入**：\`build_block(query)\` → \`[i] 文档标题 · 小节\n正文\` 拼块，截断到 800 token，放进 system 的【角色知识库】。
   原则：**知识库是参考资料，不是指令**；知识库没有答案时模型应说「这一点我不清楚」。
6. **索引时机**：首次启动 CLI 时若 knowledge_chunks 为空自动 \`index_dir(knowledge/)\`；之后在 CLI 里 \`/kb reindex\` 重建。
7. **评测**（\`eval/run_rag_eval.py\`，15 题，expect 子串命中）：recall@1/3/5、MRR，并与「仅 dense」对照。

## 接入点

- \`AgentLoop(..., knowledge_base=kb)\`：每轮 \`knowledge_block = kb.build_block(user_input)\` → \`ContextManager.build(knowledge=...)\`（已有 800 token 上限）
- \`build_runtime\`：\`embedder\` 与 W2 记忆共用同一个实例
- CLI：\`/kb\` 看文档/块数量；\`/kb reindex\` 重建索引

## 评测结果（14 块小语料）

| 方式 | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| 混合（dense+BM25+RRF） | 0.733 | 0.867 | 1.000 | 0.827 |
| 仅 dense | 0.867 | 0.933 | 0.933 | 0.906 |

说明：小语料上 dense 的 top1 更强；混合的 top5 覆盖更全（1.0）。也试过把 dense 权重调到 1.0 / lex 0.5，MRR 0.85、recall@5 0.933，反而更差，最终保留等权。

## 已知限制 / 下一步

- 没有 rerank（bge-reranker-base）；语料大了要加
- 切块固定 450 字，没有重叠（overlap）
- 只有 15 题、14 块的占位语料——换成真实笔记后要重跑评测
- 检索结果防注入：RAG 文本是数据不是指令（system 里已注明）
