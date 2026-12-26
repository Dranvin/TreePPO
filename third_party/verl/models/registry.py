"""Model architecture registry — reconstructed to match verl's public API.

Only two things here are exercised by the FSDP training path:

* ``from verl.models.registry import ModelRegistry`` — a top-level import in
  ``verl/utils/model.py`` (must succeed even though the megatron model classes it
  can load are not vendored / not used under FSDP).
* ``check_model_support_rmpad`` — a guard used by the (unused-here) verl critic
  worker to reject architectures that lack flash-attn remove-padding (varlen)
  support.

The megatron ``ModelRegistry.load_model_cls`` / ``get_weight_loader`` paths are
only hit by megatron-strategy training, which this project does not use.
"""

from typing import List, Optional, Type

import torch.nn as nn

# HF ``model_type`` values known to support flash-attention remove-padding
# (varlen) forwards. Qwen2.5-3B-Instruct reports model_type == "qwen2".
_MODELS_SUPPORTING_RMPAD = {
    "llama",
    "mistral",
    "mixtral",
    "gemma",
    "gemma2",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "qwen2_vl",
    "qwen2_5_vl",
    "phi3",
    "deepseek_v2",
    "deepseek_v3",
    "starcoder2",
    "cohere",
    "stablelm",
    "internlm2",
}


def check_model_support_rmpad(model_type: str, verbose: bool = True) -> None:
    """Raise if ``model_type`` is not known to support remove-padding.

    Mirrors verl's guard. Kept permissive: extend ``_MODELS_SUPPORTING_RMPAD`` if
    you use an architecture you know supports flash-attn varlen.
    """
    if model_type not in _MODELS_SUPPORTING_RMPAD:
        raise ValueError(
            f"Model type '{model_type}' is not in the known remove-padding support set "
            f"{sorted(_MODELS_SUPPORTING_RMPAD)}. If it does support flash-attn varlen, "
            f"add it to _MODELS_SUPPORTING_RMPAD in verl/models/registry.py; otherwise "
            f"set actor_rollout_ref.model.use_remove_padding=False."
        )


# Megatron parallel-model registry: HF architecture name ->
# (package suffix, (causal_lm_cls_name, value_cls_name)). Empty because the
# megatron model implementations are not vendored in this tree and the FSDP path
# never calls into it. Populate if/when megatron training is needed.
_MEGATRON_MODELS: dict = {}


class ModelRegistry:
    """Megatron model-class registry (API-compatible stub for the FSDP path)."""

    @staticmethod
    def load_model_cls(model_arch: str, value: bool = False) -> Optional[Type[nn.Module]]:
        entry = _MEGATRON_MODELS.get(model_arch)
        if entry is None:
            return None
        import importlib

        module_suffix, cls_names = entry
        module = importlib.import_module(
            f"verl.models.{module_suffix}.megatron.modeling_{module_suffix}_megatron"
        )
        cls_name = cls_names[1] if value else cls_names[0]
        return getattr(module, cls_name, None)

    @staticmethod
    def get_supported_archs() -> List[str]:
        return list(_MEGATRON_MODELS.keys())
