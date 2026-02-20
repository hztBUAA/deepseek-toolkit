"""
Model registry — DeepSeek model metadata, compatibility, and resource requirements.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelInfo:
    """Metadata for a DeepSeek model."""

    name: str
    hf_id: str
    api_name: Optional[str] = None
    parameters: str = ""
    architecture: str = "dense"  # dense, moe
    context_length: int = 4096
    family: str = "deepseek"  # deepseek, deepseek-coder, deepseek-r1

    # Fine-tuning capabilities
    supports_lora: bool = True
    supports_qlora: bool = True
    supports_full_finetune: bool = False

    # Resource requirements
    min_gpu_memory_fp16: str = ""
    min_gpu_memory_int8: str = ""
    min_gpu_memory_int4: str = ""
    recommended_gpus: str = ""

    # Serving
    supports_vllm: bool = True
    supports_llamacpp: bool = False
    gguf_available: bool = False

    # Tags
    tags: list[str] = field(default_factory=list)


class ModelRegistry:
    """
    Registry of all known DeepSeek models with their metadata.

    Usage::

        registry = ModelRegistry()
        model = registry.get("deepseek-v3")
        print(model.hf_id)

        for m in registry.list(family="deepseek-r1"):
            print(m.name, m.parameters)
    """

    def __init__(self):
        self._models: dict[str, ModelInfo] = {}
        self._register_defaults()

    def _register_defaults(self):
        """Register all known DeepSeek models."""

        # DeepSeek-V3
        self.register(ModelInfo(
            name="deepseek-v3",
            hf_id="deepseek-ai/DeepSeek-V3",
            api_name="deepseek-chat",
            parameters="671B (MoE, 37B active)",
            architecture="moe",
            context_length=128000,
            family="deepseek",
            supports_full_finetune=False,
            supports_qlora=False,
            min_gpu_memory_fp16="8x A100-80GB",
            min_gpu_memory_int8="4x A100-80GB",
            min_gpu_memory_int4="4x A100-80GB",
            recommended_gpus="8x A100-80GB or 8x H100",
            tags=["flagship", "moe", "chat"],
        ))

        # DeepSeek-V2.5
        self.register(ModelInfo(
            name="deepseek-v2.5",
            hf_id="deepseek-ai/DeepSeek-V2.5",
            parameters="236B (MoE, 21B active)",
            architecture="moe",
            context_length=128000,
            family="deepseek",
            min_gpu_memory_fp16="4x A100-80GB",
            min_gpu_memory_int8="2x A100-80GB",
            min_gpu_memory_int4="2x A100-80GB",
            recommended_gpus="4x A100-80GB",
            tags=["moe", "chat"],
        ))

        # DeepSeek-V2-Lite
        self.register(ModelInfo(
            name="deepseek-v2-lite",
            hf_id="deepseek-ai/DeepSeek-V2-Lite",
            parameters="16B",
            architecture="dense",
            context_length=32768,
            family="deepseek",
            supports_full_finetune=True,
            min_gpu_memory_fp16="1x A100-80GB",
            min_gpu_memory_int8="1x RTX 4090",
            min_gpu_memory_int4="1x RTX 4090",
            recommended_gpus="1x A100-80GB",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["lite", "chat"],
        ))

        # DeepSeek-R1
        self.register(ModelInfo(
            name="deepseek-r1",
            hf_id="deepseek-ai/DeepSeek-R1",
            api_name="deepseek-reasoner",
            parameters="671B (MoE, 37B active)",
            architecture="moe",
            context_length=128000,
            family="deepseek-r1",
            supports_full_finetune=False,
            supports_qlora=False,
            min_gpu_memory_fp16="8x A100-80GB",
            min_gpu_memory_int8="4x A100-80GB",
            min_gpu_memory_int4="4x A100-80GB",
            recommended_gpus="8x A100-80GB or 8x H100",
            tags=["reasoning", "moe", "flagship"],
        ))

        # DeepSeek-R1-Distill-Qwen-32B
        self.register(ModelInfo(
            name="deepseek-r1-distill-qwen-32b",
            hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            parameters="32B",
            architecture="dense",
            context_length=32768,
            family="deepseek-r1",
            supports_full_finetune=False,
            min_gpu_memory_fp16="1x A100-80GB",
            min_gpu_memory_int8="1x A100-80GB",
            min_gpu_memory_int4="1x RTX 4090",
            recommended_gpus="1x A100-80GB",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["reasoning", "distill"],
        ))

        # DeepSeek-R1-Distill-Qwen-14B
        self.register(ModelInfo(
            name="deepseek-r1-distill-qwen-14b",
            hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            parameters="14B",
            architecture="dense",
            context_length=32768,
            family="deepseek-r1",
            supports_full_finetune=True,
            min_gpu_memory_fp16="1x RTX 4090",
            min_gpu_memory_int8="1x RTX 3090",
            min_gpu_memory_int4="1x RTX 3090",
            recommended_gpus="1x RTX 4090",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["reasoning", "distill"],
        ))

        # DeepSeek-R1-Distill-Qwen-7B
        self.register(ModelInfo(
            name="deepseek-r1-distill-qwen-7b",
            hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            parameters="7B",
            architecture="dense",
            context_length=32768,
            family="deepseek-r1",
            supports_full_finetune=True,
            min_gpu_memory_fp16="1x RTX 4090",
            min_gpu_memory_int8="1x RTX 3090",
            min_gpu_memory_int4="1x RTX 3090",
            recommended_gpus="1x RTX 4090",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["reasoning", "distill", "starter"],
        ))

        # DeepSeek-R1-Distill-Llama-70B
        self.register(ModelInfo(
            name="deepseek-r1-distill-llama-70b",
            hf_id="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            parameters="70B",
            architecture="dense",
            context_length=32768,
            family="deepseek-r1",
            supports_full_finetune=False,
            min_gpu_memory_fp16="2x A100-80GB",
            min_gpu_memory_int8="1x A100-80GB",
            min_gpu_memory_int4="1x A100-80GB",
            recommended_gpus="2x A100-80GB",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["reasoning", "distill", "llama"],
        ))

        # DeepSeek-R1-Distill-Llama-8B
        self.register(ModelInfo(
            name="deepseek-r1-distill-llama-8b",
            hf_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
            parameters="8B",
            architecture="dense",
            context_length=32768,
            family="deepseek-r1",
            supports_full_finetune=True,
            min_gpu_memory_fp16="1x RTX 4090",
            min_gpu_memory_int8="1x RTX 3090",
            min_gpu_memory_int4="1x RTX 3090",
            recommended_gpus="1x RTX 4090",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["reasoning", "distill", "llama", "starter"],
        ))

        # DeepSeek-Coder-V2
        self.register(ModelInfo(
            name="deepseek-coder-v2",
            hf_id="deepseek-ai/DeepSeek-Coder-V2-Instruct",
            parameters="236B (MoE, 21B active)",
            architecture="moe",
            context_length=128000,
            family="deepseek-coder",
            supports_full_finetune=False,
            min_gpu_memory_fp16="4x A100-80GB",
            min_gpu_memory_int8="2x A100-80GB",
            min_gpu_memory_int4="2x A100-80GB",
            recommended_gpus="4x A100-80GB",
            tags=["code", "moe"],
        ))

        # DeepSeek-Coder-V2-Lite
        self.register(ModelInfo(
            name="deepseek-coder-v2-lite",
            hf_id="deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct",
            parameters="16B",
            architecture="dense",
            context_length=128000,
            family="deepseek-coder",
            supports_full_finetune=True,
            min_gpu_memory_fp16="1x A100-80GB",
            min_gpu_memory_int8="1x RTX 4090",
            min_gpu_memory_int4="1x RTX 4090",
            recommended_gpus="1x A100-80GB",
            supports_llamacpp=True,
            gguf_available=True,
            tags=["code", "lite"],
        ))

    def register(self, model: ModelInfo):
        """Register a model in the registry."""
        self._models[model.name] = model

    def get(self, name: str) -> Optional[ModelInfo]:
        """
        Get model info by name.

        Supports fuzzy matching: "deepseek-v3", "v3", "DeepSeek-V3" all work.
        """
        # Exact match
        if name in self._models:
            return self._models[name]

        # Case-insensitive match
        name_lower = name.lower().strip()
        for key, model in self._models.items():
            if key.lower() == name_lower:
                return model

        # Partial match
        for key, model in self._models.items():
            if name_lower in key.lower() or name_lower in model.hf_id.lower():
                return model

        # Match by API name
        for model in self._models.values():
            if model.api_name and name_lower == model.api_name.lower():
                return model

        return None

    def list(
        self,
        family: Optional[str] = None,
        architecture: Optional[str] = None,
        tag: Optional[str] = None,
        supports_qlora: Optional[bool] = None,
        supports_llamacpp: Optional[bool] = None,
    ) -> list[ModelInfo]:
        """
        List models with optional filtering.

        Args:
            family: Filter by model family.
            architecture: Filter by architecture (dense, moe).
            tag: Filter by tag.
            supports_qlora: Filter by QLoRA support.
            supports_llamacpp: Filter by llama.cpp support.

        Returns:
            List of matching ModelInfo objects.
        """
        result = list(self._models.values())

        if family:
            result = [m for m in result if m.family == family]
        if architecture:
            result = [m for m in result if m.architecture == architecture]
        if tag:
            result = [m for m in result if tag in m.tags]
        if supports_qlora is not None:
            result = [m for m in result if m.supports_qlora == supports_qlora]
        if supports_llamacpp is not None:
            result = [m for m in result if m.supports_llamacpp == supports_llamacpp]

        return result

    def all(self) -> list[ModelInfo]:
        """Return all registered models."""
        return list(self._models.values())

    def summary_table(self) -> str:
        """Return a formatted table of all models."""
        lines = []
        header = f"{'Name':<40} {'Params':<25} {'Arch':<6} {'LoRA':<5} {'QLoRA':<6} {'GGUF':<5}"
        lines.append(header)
        lines.append("-" * len(header))

        for model in self._models.values():
            lora = "Y" if model.supports_lora else "-"
            qlora = "Y" if model.supports_qlora else "-"
            gguf = "Y" if model.gguf_available else "-"
            lines.append(
                f"{model.name:<40} {model.parameters:<25} {model.architecture:<6} "
                f"{lora:<5} {qlora:<6} {gguf:<5}"
            )

        return "\n".join(lines)

    def __repr__(self):
        return f"ModelRegistry({len(self._models)} models)"
