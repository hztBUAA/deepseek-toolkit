"""
DeepSeek Toolkit — Practical tools for working with DeepSeek models.

Fine-tuning, inference optimization, evaluation, and deployment utilities.
"""

__version__ = "0.1.0"
__author__ = "DeepSeek Toolkit Contributors"

from deepseek_toolkit.client import DeepSeekClient
from deepseek_toolkit.models import ModelRegistry, ModelInfo

__all__ = [
    "DeepSeekClient",
    "ModelRegistry",
    "ModelInfo",
]
