"""Quantization config registering the hybrid NVFP4 kernel.

Subclasses vLLM's ModelOptMixedPrecisionConfig and swaps the kernel on every
NVFP4 (W4A4) linear method for the hybrid Marlin/CUTLASS dispatcher. Claimed
only when the user explicitly passes --quantization modelopt_hybrid.
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4LinearMethod,
)

from .kernel import M_THRESHOLD, HybridNvFp4LinearKernel

logger = init_logger(__name__)


@register_quantization_config("modelopt_hybrid")
class ModelOptHybridMixedConfig(ModelOptMixedPrecisionConfig):
    def get_name(self):
        return "modelopt_hybrid"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        # Opt-in only: never claim a checkpoint unless explicitly requested.
        if user_quant != "modelopt_hybrid":
            return None
        base = ModelOptMixedPrecisionConfig.override_quantization_method(
            hf_quant_cfg, user_quant, hf_config=hf_config
        )
        return "modelopt_hybrid" if base == "modelopt_mixed" else None

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, ModelOptNvFp4LinearMethod):
            ok, why = HybridNvFp4LinearKernel.is_supported()
            if not ok:
                raise ValueError(
                    f"modelopt_hybrid was requested but the hybrid NVFP4 "
                    f"kernel is unsupported here: {why}"
                )
            method.kernel = HybridNvFp4LinearKernel(NvFp4LinearLayerConfig())
            logger.info_once(
                "Using HybridNvFp4LinearKernel (marlin < %d tokens <= cutlass) "
                "for NVFP4 linear layers",
                M_THRESHOLD,
            )
        return method
