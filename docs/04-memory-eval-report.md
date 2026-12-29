# 长期记忆评测报告（W2）

场景数：12，通过：12

| id | 能力 | 结果 | 活跃记忆 | 未通过检查 |
|---|---|---|---|---|
| extract-01 | information_extraction | PASS | 用户叫小明，是人工智能专业的大四学生 | - |
| extract-02 | information_extraction | PASS | 用户最喜欢喝拿铁 | - |
| extract-03 | information_extraction | PASS | 用户对猫毛过敏 | - |
| multi-01 | multi_session | PASS | 用户最近在准备考研 / 用户计划考计算机方向的研究生 | - |
| multi-02 | multi_session | PASS | 用户周末喜欢去爬山 / 用户最好的朋友叫阿杰 | - |
| temporal-01 | temporal | PASS | 用户昨天退掉了那台机械键盘 | - |
| temporal-02 | temporal | PASS | 用户上个月开始学吉他 / 用户这个月已经能弹一首曲子了 | - |
| update-01 | knowledge_update | PASS | 用户改喝美式，不喝拿铁了 | - |
| update-02 | knowledge_update | PASS | 用户决定去读研 | - |
| update-03 | knowledge_update | PASS | 用户搬到了上海 | - |
| abstain-01 | abstention | PASS | （空） | - |
| abstain-02 | abstention | PASS | （空） | - |

> 生成方式：\`python eval/run_memory_eval.py\`（抽取器 = Qwen3.5-4B，temperature=0.1；embedding = bge-small-zh-v1.5）。
