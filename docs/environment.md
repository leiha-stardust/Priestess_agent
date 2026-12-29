# 环境记录（2026-12-29）

## 两个「环境」是分开的

| 用途 | 用什么 | 说明 |
|---|---|---|
| 推理 | llama.cpp（`tools/llama.cpp/llama-server.exe`） | 不依赖 python 环境，Day-1 已验证 |
| 训练 / 评测 / 后端 | conda env `preserver`（Python 3.11.18） | 本次新建，不动你原有环境 |

## preserver 环境

`conda create -n preserver python=3.11 -y`，安装脚本 `scripts/setup_env.ps1`，锁定清单 `requirements.lock.txt`。

关键版本：
- torch 2.14.1+cu132，torchvision 0.29.1+cu132（Windows 上 unsloth 要求 torch<2.15，所以选 2.14.1+cu132）
- transformers 5.27.1，tokenizers 0.23.3，datasets 5.2.0，accelerate 1.16.0
- peft 0.22.0，trl 1.20.0，bitsandbytes 0.51.0，triton-windows 3.9.0.post30
- unsloth 2026.12.17，unsloth_zoo 2026.12.14（unsloth 用 `--no-deps` 装，依赖手动补齐）
- fastapi 0.170.1，uvicorn 0.58.0，pydantic 2.14.4，httpx 0.29.0，pytest 9.2.0，pytest-asyncio，aiosqlite，sse-starlette

已验证：
- `torch.cuda.is_available() == True`，识别 RTX 4060 Laptop，CUDA matmul 通过
- bitsandbytes 4-bit NF4 量化/反量化 CUDA roundtrip 通过
- `import unsloth` 正常，打印 patching 提示

已知问题/注意：
- **xformers 没装**（Windows cu132 没有对应 wheel，pip check 会报一条）。unsloth 可 import；若训练阶段因此报错，走备用路径：PEFT + TRL + bitsandbytes 4bit（同一套 torch/transformers）
- 用 torch 时 ⚠️ 若走代理访问 download.pytorch.org（直连 2.9MB/s，代理 27.7MB/s）
- 训练前别忘了关 llama-server 释放显存

## 命令速查

```powershell
# 激活（PowerShell）
conda activate preserver
# 或直接用解释器
C:\Users\leiha\anaconda3\envs\preserver\python.exe -V

# 跑后端测试（后面 W1 用）
C:\Users\leiha\anaconda3\envs\preserver\python.exe -m pytest -q
```
