# Preserver-Agent

> 基于 Qwen3.5-4B（LoRA 角色微调）的本地化角色智能体：自研 Agent Harness + 长期记忆 + 角色知识库 RAG + 工具调用 + 系统化评测，全部在单台 8GB 显存笔记本上跑通。

## 当前状态

- [x] W0 Day-1：llama.cpp + Qwen3.5-4B Q4_K_M 本地推理跑通（~55–73 tok/s，显存 ~3.2GB，工具调用可用）
- [x] 环境：conda env `preserver`（Python 3.11 + torch 2.14.1+cu132 + transformers 5.27.1 + peft/trl/unsloth）
- [x] W1：Harness 竖切片（ModelAdapter / PromptManager / ContextManager / AgentLoop / ToolRegistry / SQLite / trace / CLI）—— 27 个 pytest 全绿；真模型 4 轮冒烟通过（get_time / note_create / note_list）
- [ ] W2：角色层 + 记忆 v1
- [ ] W3：RAG
- [ ] W4：评测基建 + base 基线
- [ ] W5：数据 + QLoRA + 量化 + 复测
- [ ] W6：Web 前端 + 包装

## 目录

```
backend/         Agent Harness：config / schemas / llm / core / tools / db / obs / cli
characters/      角色卡（presever.md）
tests/           pytest（FakeModel，不依赖真模型）
docs/            设计文档、Day-1 记录、环境记录、W1 报告
scripts/         Day-1 冒烟、W1 冒烟、环境安装脚本
requirements.lock.txt
models/          本地 GGUF（不进 git）
tools/           llama.cpp 二进制（不进 git）
```

## 快速开始

```powershell
# 1) 启动本地推理服务（需先解压 llama.cpp 到 tools/llama.cpp，GGUF 放到 models/）
.\tools\llama.cpp\llama-server.exe -m models\Qwen3.5-4B-Q4_K_M.gguf `
  -c 8192 -ngl 99 --host 127.0.0.1 --port 8080 --jinja --reasoning-budget 0

# 2) 冒烟测试
$code = Get-Content scripts\day1_smoke_test.py -Raw -Encoding UTF8
$code | C:\Users\leiha\anaconda3\envs\preserver\python.exe -

# 3) 训练/评测环境
conda activate preserver
```

## 文档

- [设计方案 v1](docs/00-design-v1.md)
- [Day-1 环境自检记录](docs/day1-verification.md)
- [环境记录](docs/environment.md)

## 说明

本项目为个人学习/求职用途，非商业。角色「普瑞赛斯」及其世界观来自《明日方舟》（Hypergryph），本项目不包含、不分发任何游戏原始素材。
