# Preserver-Agent 环境安装脚本（preserver conda env, Python 3.11）
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\leiha\anaconda3\envs\preserver\python.exe'
if (-not (Test-Path $py)) { Write-Host 'preserver env missing: conda create -n preserver python=3.11 -y'; exit 1 }

$env:HTTP_PROXY  = 'http://127.0.0.1:7897'
$env:HTTPS_PROXY = 'http://127.0.0.1:7897'

Write-Host '== [1] pip basics'
& $py -m pip install --upgrade pip setuptools wheel 2>&1 | Select-Object -Last 2

Write-Host '== [2] torch cu132 (2.14.1) + torchvision'
& $py -m pip install torch==2.14.1+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132 2>&1 | Select-Object -Last 3

Write-Host '== [3] verify torch cuda'
$code = @'
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
if torch.cuda.is_available():
    x = torch.randn(512, 512, device='cuda')
    print('matmul ok', bool((x @ x).sum() != 0))
'@
$code | & $py -

Write-Host '== [4] core ML stack'
& $py -m pip install "transformers==5.27.1" "peft==0.22.0" "trl==1.20.0" "accelerate==1.16.0" "datasets>=3.4.1,<=5.2.0" sentencepiece protobuf einops safetensors "huggingface_hub>=0.34" bitsandbytes triton-windows 2>&1 | Select-Object -Last 3

Write-Host '== [5] unsloth (no-deps) + unsloth_zoo'
& $py -m pip install --no-deps unsloth 2>&1 | Select-Object -Last 2
& $py -m pip install unsloth_zoo 2>&1 | Select-Object -Last 3

Write-Host '== [6] backend / eval deps'
& $py -m pip install fastapi "uvicorn[standard]" pydantic pydantic-settings httpx pytest pytest-asyncio aiosqlite sse-starlette pyyaml 2>&1 | Select-Object -Last 2

Write-Host '== [7] verify imports'
$code2 = @'
import importlib, sys
for m in ['torch','transformers','peft','trl','accelerate','datasets','bitsandbytes','fastapi','pytest','aiosqlite']:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, '__version__', 'ok'))
    except Exception as e:
        print(m, 'FAILED:', type(e).__name__, str(e)[:200])
try:
    import unsloth
    print('unsloth imported OK')
except Exception as e:
    print('unsloth FAILED:', type(e).__name__, str(e)[:300])
'@
$code2 | & $py -
Write-Host 'SETUP DONE'
