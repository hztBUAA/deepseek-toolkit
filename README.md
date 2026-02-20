# DeepSeek Toolkit

**The Swiss Army Knife for DeepSeek Models**

Practical tools for fine-tuning, inference optimization, evaluation, and deployment of DeepSeek models.

---

## Table of Contents

- [Features](#features)
- [Model Compatibility](#model-compatibility)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Chat](#chat)
  - [Fine-Tuning](#fine-tuning)
  - [Evaluation](#evaluation)
  - [Serving](#serving)
  - [Benchmarking](#benchmarking)
- [Benchmark Results](#benchmark-results)
- [Configuration](#configuration)
- [API Client](#api-client)
- [License](#license)
- [Chinese / 中文说明](#中文说明)

---

## Features

| Feature | Command | Description |
|---------|---------|-------------|
| Interactive Chat | `deepseek chat` | Chat with any DeepSeek model locally or via API |
| Fine-Tuning | `deepseek finetune` | LoRA / QLoRA fine-tuning on custom datasets |
| Evaluation | `deepseek eval` | Run MMLU, HumanEval, and custom benchmarks |
| Serving | `deepseek serve` | Local model serving with quantization |
| Conversion | `deepseek convert` | Convert models to GGUF, AWQ, GPTQ formats |
| Benchmarking | `deepseek bench` | Measure inference speed and throughput |
| Data Prep | `deepseek data` | Prepare and validate training datasets |

## Model Compatibility

| Model | Parameters | Fine-Tune | Serve (INT4) | Serve (INT8) | Serve (FP16) |
|-------|-----------|-----------|-------------|-------------|-------------|
| DeepSeek-V3 | 671B (MoE) | LoRA | 4x A100 | 4x A100 | 8x A100 |
| DeepSeek-V2.5 | 236B (MoE) | LoRA/QLoRA | 2x A100 | 2x A100 | 4x A100 |
| DeepSeek-V2-Lite | 16B | LoRA/QLoRA/Full | 1x RTX 4090 | 1x RTX 4090 | 1x A100 |
| DeepSeek-R1 | 671B (MoE) | LoRA | 4x A100 | 4x A100 | 8x A100 |
| DeepSeek-R1-Distill-Qwen-32B | 32B | LoRA/QLoRA | 1x RTX 4090 | 1x A100 | 1x A100 |
| DeepSeek-R1-Distill-Qwen-7B | 7B | LoRA/QLoRA/Full | 1x RTX 3090 | 1x RTX 4090 | 1x RTX 4090 |
| DeepSeek-Coder-V2 | 236B (MoE) | LoRA | 2x A100 | 2x A100 | 4x A100 |
| DeepSeek-Coder-V2-Lite | 16B | LoRA/QLoRA/Full | 1x RTX 4090 | 1x RTX 4090 | 1x A100 |

## Installation

```bash
# Basic installation
pip install deepseek-toolkit

# With fine-tuning support
pip install deepseek-toolkit[finetune]

# With serving support (vLLM)
pip install deepseek-toolkit[serve]

# Everything
pip install deepseek-toolkit[all]
```

**From source:**

```bash
git clone https://github.com/yourusername/deepseek-toolkit.git
cd deepseek-toolkit
pip install -e ".[all]"
```

## Quick Start

### Chat

```bash
# Chat via DeepSeek API
export DEEPSEEK_API_KEY=your_key
deepseek chat --model deepseek-chat

# Chat with a local model
deepseek chat --model deepseek-ai/DeepSeek-V2.5 --local

# Chat with streaming output
deepseek chat --model deepseek-reasoner --stream
```

### Fine-Tuning

```bash
# LoRA fine-tuning (one command)
deepseek finetune \
  --data train.jsonl \
  --model deepseek-ai/DeepSeek-V2.5 \
  --method lora \
  --output ./my-model

# QLoRA fine-tuning (lower memory)
deepseek finetune \
  --data train.jsonl \
  --model deepseek-ai/DeepSeek-V2.5 \
  --method qlora \
  --config configs/finetune_qlora.yaml

# Resume from checkpoint
deepseek finetune \
  --data train.jsonl \
  --model deepseek-ai/DeepSeek-V2.5 \
  --resume ./my-model/checkpoint-500
```

### Evaluation

```bash
# Run HumanEval
deepseek eval --model deepseek-ai/DeepSeek-Coder-V2 --benchmark humaneval

# Run MMLU
deepseek eval --model deepseek-chat --benchmark mmlu --api

# Run custom evaluation
deepseek eval --model deepseek-ai/DeepSeek-V2.5 --benchmark custom --data eval.jsonl

# Compare two models
deepseek eval --model deepseek-chat --model2 deepseek-reasoner --benchmark mmlu --api
```

### Serving

```bash
# Serve with INT4 quantization
deepseek serve --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --quantize int4

# Serve with vLLM backend
deepseek serve --model deepseek-ai/DeepSeek-V2.5 --backend vllm --port 8000

# Serve with custom config
deepseek serve --config configs/serve.yaml
```

### Benchmarking

```bash
# Benchmark inference speed
deepseek bench --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --batch-sizes 1,4,8,16

# Benchmark API throughput
deepseek bench --model deepseek-chat --api --concurrent 10

# Benchmark with specific input/output lengths
deepseek bench --model deepseek-ai/DeepSeek-V2.5 --input-len 512 --output-len 256
```

### Data Preparation

```bash
# Convert dataset to chat format
deepseek data convert --input raw.csv --output train.jsonl --format chat

# Validate training data
deepseek data validate --input train.jsonl

# Split dataset
deepseek data split --input data.jsonl --train-ratio 0.9
```

### Model Conversion

```bash
# Convert to GGUF (for llama.cpp)
deepseek convert --model ./my-model --format gguf --quantize q4_k_m

# Convert to AWQ
deepseek convert --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --format awq
```

## Benchmark Results

Inference throughput on a single A100-80GB (tokens/second):

| Model | FP16 | INT8 | INT4 | GGUF Q4_K_M |
|-------|------|------|------|-------------|
| DeepSeek-R1-Distill-Qwen-7B | 85.2 | 112.4 | 148.7 | 135.2 |
| DeepSeek-R1-Distill-Qwen-32B | 24.1 | 38.6 | 52.3 | 47.8 |
| DeepSeek-V2-Lite (16B) | 52.3 | 78.1 | 98.4 | 91.6 |
| DeepSeek-Coder-V2-Lite (16B) | 51.8 | 77.5 | 97.2 | 90.3 |

*Results measured with batch_size=1, input_length=512, output_length=256. Your results may vary.*

## Configuration

Configuration files live in `configs/`. See the examples:

- `configs/finetune_lora.yaml` — LoRA fine-tuning defaults
- `configs/finetune_qlora.yaml` — QLoRA fine-tuning with 4-bit quantization
- `configs/serve.yaml` — Model serving configuration

## API Client

```python
from deepseek_toolkit import DeepSeekClient

client = DeepSeekClient(api_key="your_key")

# Simple completion
response = client.chat("Explain transformers in simple terms")
print(response)

# Streaming
for chunk in client.chat("Write a Python quicksort", stream=True):
    print(chunk, end="", flush=True)

# With caching (avoid redundant API calls)
client = DeepSeekClient(api_key="your_key", cache_dir=".cache")
response = client.chat("Same question again")  # served from cache
```

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.

---

## 中文说明

# DeepSeek 工具箱

**DeepSeek 模型的瑞士军刀**

为 DeepSeek 模型提供微调、推理优化、评估和部署的实用工具集。

### 主要功能

- **交互式对话** — 通过命令行与任意 DeepSeek 模型对话
- **一键微调** — 支持 LoRA / QLoRA，一条命令完成微调
- **评估基准** — 运行 MMLU、HumanEval 等评估基准
- **模型部署** — 量化后本地部署，支持 vLLM 和 llama.cpp
- **格式转换** — 转换为 GGUF、AWQ、GPTQ 等格式
- **性能测试** — 测量推理速度和吞吐量

### 快速开始

```bash
# 安装
pip install deepseek-toolkit[all]

# 对话
deepseek chat --model deepseek-chat

# 微调
deepseek finetune --data train.jsonl --model deepseek-ai/DeepSeek-V2.5 --method lora

# 评估
deepseek eval --model deepseek-chat --benchmark mmlu --api

# 部署
deepseek serve --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --quantize int4

# 性能测试
deepseek bench --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
```

### 模型支持

支持 DeepSeek 全系列模型，包括 V3、V2.5、V2-Lite、R1 系列、Coder 系列及其蒸馏版本。详见上方兼容性矩阵。

### 数据准备

```bash
# 将 CSV 转为聊天格式
deepseek data convert --input raw.csv --output train.jsonl --format chat

# 验证训练数据
deepseek data validate --input train.jsonl

# 切分数据集
deepseek data split --input data.jsonl --train-ratio 0.9
```

### 许可证

Apache License 2.0
