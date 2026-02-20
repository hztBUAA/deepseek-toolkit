"""
Local model serving — vLLM, transformers, and llama.cpp backends.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

try:
    import yaml
except ImportError:
    yaml = None


@dataclass
class ServeConfig:
    """Configuration for model serving."""

    model_name: str = ""
    backend: str = "vllm"  # vllm, transformers, llamacpp
    quantize: str = "none"  # none, int4, int8, awq, gptq
    port: int = 8000
    host: str = "0.0.0.0"
    config_path: Optional[str] = None

    # vLLM options
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    max_num_seqs: int = 256
    dtype: str = "auto"
    enforce_eager: bool = False

    # llama.cpp options
    n_ctx: int = 4096
    n_gpu_layers: int = -1  # -1 = all layers on GPU

    # Auth
    api_key: Optional[str] = None

    def __post_init__(self):
        if self.config_path:
            self._load_from_yaml(self.config_path)

    def _load_from_yaml(self, path: str):
        """Override fields from a YAML config file."""
        if yaml is None:
            raise ImportError("PyYAML is required: pip install pyyaml")
        with open(path) as f:
            data = yaml.safe_load(f)
        if data is None:
            return
        for key, value in data.items():
            if hasattr(self, key):
                setattr(self, key, value)


def start_server(cfg: ServeConfig):
    """
    Start a model serving endpoint based on the configuration.

    Supports three backends:
        - vllm: High-throughput serving with PagedAttention
        - transformers: Simple serving with HuggingFace transformers
        - llamacpp: Serving with llama.cpp (GGUF models)
    """
    backend_map = {
        "vllm": _serve_vllm,
        "transformers": _serve_transformers,
        "llamacpp": _serve_llamacpp,
    }

    serve_fn = backend_map.get(cfg.backend)
    if serve_fn is None:
        raise ValueError(f"Unknown backend: {cfg.backend}. Choose from: {list(backend_map)}")

    serve_fn(cfg)


def _serve_vllm(cfg: ServeConfig):
    """Serve using vLLM."""
    try:
        from vllm import LLM, SamplingParams
        from vllm.entrypoints.openai.api_server import run_server
    except ImportError:
        # Fall back to launching vllm via command line
        _serve_vllm_cli(cfg)
        return

    _serve_vllm_cli(cfg)


def _serve_vllm_cli(cfg: ServeConfig):
    """Serve using vLLM via the command line interface."""
    import subprocess
    import sys

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", cfg.model_name,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "--max-model-len", str(cfg.max_model_len),
        "--gpu-memory-utilization", str(cfg.gpu_memory_utilization),
        "--tensor-parallel-size", str(cfg.tensor_parallel_size),
        "--max-num-seqs", str(cfg.max_num_seqs),
        "--dtype", cfg.dtype,
        "--trust-remote-code",
    ]

    if cfg.quantize == "awq":
        cmd.extend(["--quantization", "awq"])
    elif cfg.quantize == "gptq":
        cmd.extend(["--quantization", "gptq"])
    elif cfg.quantize in ("int4", "int8"):
        # Use bitsandbytes quantization
        cmd.extend(["--quantization", "bitsandbytes",
                     "--load-format", "bitsandbytes"])

    if cfg.enforce_eager:
        cmd.append("--enforce-eager")

    if cfg.api_key:
        cmd.extend(["--api-key", cfg.api_key])

    print(f"Starting vLLM server: {' '.join(cmd)}")
    subprocess.run(cmd)


def _serve_transformers(cfg: ServeConfig):
    """
    Serve using a simple FastAPI + transformers server.

    Provides an OpenAI-compatible /v1/chat/completions endpoint.
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
        import uvicorn
    except ImportError as e:
        raise ImportError(
            f"Missing dependency: {e}. Install with: "
            "pip install fastapi uvicorn torch transformers"
        )

    # Load model
    print(f"Loading model {cfg.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)

    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if cfg.quantize == "int4":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif cfg.quantize == "int8":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **model_kwargs)

    # Build FastAPI app
    app = FastAPI(title="DeepSeek Toolkit Serving")

    class ChatMessage(BaseModel):
        role: str
        content: str

    class ChatRequest(BaseModel):
        model: str = cfg.model_name
        messages: list[ChatMessage]
        temperature: float = 0.7
        max_tokens: int = 2048
        stream: bool = False

    class ChatChoice(BaseModel):
        index: int = 0
        message: ChatMessage
        finish_reason: str = "stop"

    class ChatResponse(BaseModel):
        id: str = "chatcmpl-toolkit"
        object: str = "chat.completion"
        choices: list[ChatChoice]

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest):
        if request.stream:
            raise HTTPException(501, "Streaming not supported in transformers backend. Use vLLM.")

        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature if request.temperature > 0 else None,
                do_sample=request.temperature > 0,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

        return ChatResponse(
            choices=[ChatChoice(message=ChatMessage(role="assistant", content=response_text))]
        )

    @app.get("/v1/models")
    async def list_models():
        return {
            "data": [{"id": cfg.model_name, "object": "model", "owned_by": "deepseek-toolkit"}]
        }

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    print(f"Starting transformers server on {cfg.host}:{cfg.port}")
    uvicorn.run(app, host=cfg.host, port=cfg.port)


def _serve_llamacpp(cfg: ServeConfig):
    """Serve using llama.cpp via llama-cpp-python."""
    try:
        from llama_cpp import Llama
        from llama_cpp.server.app import create_app, Settings
    except ImportError:
        # Fall back to command line llama-cpp-python server
        _serve_llamacpp_cli(cfg)
        return

    settings = Settings(
        model=cfg.model_name,
        host=cfg.host,
        port=cfg.port,
        n_ctx=cfg.n_ctx,
        n_gpu_layers=cfg.n_gpu_layers,
    )

    app = create_app(settings=settings)

    import uvicorn
    print(f"Starting llama.cpp server on {cfg.host}:{cfg.port}")
    uvicorn.run(app, host=cfg.host, port=cfg.port)


def _serve_llamacpp_cli(cfg: ServeConfig):
    """Serve using llama-cpp-python via command line."""
    import subprocess
    import sys

    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", cfg.model_name,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "--n_ctx", str(cfg.n_ctx),
        "--n_gpu_layers", str(cfg.n_gpu_layers),
    ]

    print(f"Starting llama.cpp server: {' '.join(cmd)}")
    subprocess.run(cmd)
