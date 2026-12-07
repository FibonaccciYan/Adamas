try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from adamas.models import LlamaForCausalLM, Qwen3ForCausalLM

__version__ = "0.0.1"

__all__ = [
    "LlamaForCausalLM",
    "Qwen3ForCausalLM",
]
