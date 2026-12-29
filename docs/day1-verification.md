# Day-1 环境自检记录（2026-12-29 实测）

## 硬件 / 运行环境
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB VRAM，驱动 616.92（CUDA UMD 13.4）
- 系统内存 15.7 GB；磁盘 C: 58.2 GB 空闲，D: 37.7 GB 空闲
- llama.cpp: build b13759 (1.2.0-dev, commit fb64e154a)，官方 win-cuda-12.4-x64 包
  - 解压在 `tools/llama.cpp/`（含 ggml-cuda.dll 762 MB）
  - 只下主包就够：`cudart-llama-bin-win-cuda-12.4-x64.zip` 下载失败也不影响，GGUF 正常上 GPU
- 模型: `models/Qwen3.5-4B-Q4_K_M.gguf`（2,740,937,888 字节），来自 `unsloth/Qwen3.5-4B-GGUF`，经 hf-mirror.com 下载（约 138 秒，~19 MB/s）

## 启动命令
```powershell
.\tools\llama.cpp\llama-server.exe -m models\Qwen3.5-4B-Q4_K_M.gguf -c 8192 -ngl 99 `
  --host 127.0.0.1 --port 8080 --jinja --reasoning-budget 0
```

## 实测结果（单条请求，非思考模式）
| 项目 | 数值 |
|---|---|
| 权重显存 + KV（-c 8192，n_slots 4，unified KV 32768） | **3250 MiB / 8188 MiB**（释放后回到 0） |
| Decode 速度 | **52–73 tok/s**（llama-server 日志 72–73 tok/s） |
| Prompt eval 速度 | ~2000 tok/s（缓存命中时更快） |
| TTFT（短上下文） | 0.09–0.48 s |
| 13*17 回答 | 221（正确） |
| 角色回应 | 正常按 system prompt 称呼"预言家" |

## 工具调用验证
- 弱工具描述（无可选参数、未强调整形）→ **0/2**，模型直接用角色口吻回答，不调用工具。
- 清晰工具描述（"当用户询问现在几点时必须调用" + required 参数 + 2 个工具可选）→ **4/4 命中 tool_calls**，
  参数正确（`{"timezone":"Asia/Shanghai"}`、`{"text":"明天下午三点交作业"}`），finish_reason=tool_calls，耗时 0.44–0.77 s。
- 结论：**工具描述与 required 字段的写法直接决定是否调用**，这是 Harness 设计的硬要求；
  llama.cpp 正确解析 Qwen3.5 的 XML tool_call 格式为 OpenAI 风格 tool_calls。

## PyTorch 环境现状（问题：base 的 torch 坏了）
| 环境 | Python | torch | 状态 |
|---|---|---|---|
| base (C:\Users\leiha\anaconda3) | 3.11.7 | 2.12.1 | **import 失败**（WinError 1114 c10.dll）；transformers 4.57.6 过旧（Qwen3.5 需 transformers 5.x，当前 5.27.1） |
| pytorch_new | 3.8.20 | 2.3.0+cu121 | CUDA 可用（matmul 通过），但 Python 3.8 太旧，装不上新库 |
| YOLO11 | 3.10.16 | 2.5.1 | CUDA 可用 |
| seq2seq_trans | 3.9.25 | 2.8.0+cpu | 无 CUDA |
| django_final | 3.10.20 | 无 torch | — |

**结论**：训练/评测需新建 conda 环境（python 3.11/3.12 + 新 torch + transformers 5.x + peft/trl/accelerate/bitsandbytes/unsloth）。
推理（llama-server）不需要 python 环境。

## 留下的文件
- `models/Qwen3.5-4B-Q4_K_M.gguf`
- `tools/llama.cpp/`（llama-server.exe 等）
- `downloads/llama-b13759-bin-win-cuda-12.4-x64.zip`
- `scripts/day1_smoke_test.py`、`scripts/day1_tool_probe.py`
