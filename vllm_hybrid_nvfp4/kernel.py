"""Hybrid NVFP4 linear kernel: dispatch on token count M.

Measured on RTX PRO 6000 Blackwell (sm_120), Qwen3.6-27B MLP shapes:

    M       marlin W4A16     cutlass W4A4
    1       0.025 ms         0.101 ms      <- marlin 4x faster (decode)
    64      0.064 ms         0.045 ms      <- crossover region
    16384   19.6 ms          5.5 ms        <- cutlass 3.5x faster (prefill)

Marlin dequantizes weights to bf16 and is memory-bound-friendly at small M;
CUTLASS runs native FP4 tensor cores and wins once the GEMM is compute-bound.
Holding both weight formats costs one extra copy of the FP4 weights in VRAM.

The dispatch lives inside a custom op: vLLM compiles the model with backed
dynamic shapes and evaluate_guards=False, so a Python branch on the symbolic
token count would be traced once (with a large example M) and baked into the
compiled graph for every size — decode would silently run the CUTLASS path.
As an opaque op, the branch re-evaluates eagerly per call and per CUDA-graph
capture, so each captured decode size records the Marlin kernels.
"""

import os

import torch

from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant
from vllm.model_executor.kernels.linear.nvfp4.base import (
    NvFp4LinearKernel,
    NvFp4LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.nvfp4.cutlass import (
    CutlassNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.marlin import (
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    slice_nvfp4_output,
)
from vllm.utils.torch_utils import direct_register_custom_op

# Below this many tokens the Marlin W4A16 path is used, at or above it the
# CUTLASS W4A4 path. Crossover measured at M ~= 64-128 on sm_120; decode
# batches (max_num_seqs 8, cudagraph capture sizes <= 16) stay well under it.
M_THRESHOLD = int(os.environ.get("HYBRID_NVFP4_M_THRESHOLD", "128"))


def _hybrid_nvfp4_gemm(
    x: torch.Tensor,
    marlin_weight: torch.Tensor,
    marlin_weight_scale: torch.Tensor,
    marlin_weight_global_scale: torch.Tensor,
    marlin_workspace: torch.Tensor,
    cutlass_weight: torch.Tensor,
    cutlass_weight_scale: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    alpha: torch.Tensor,
    size_n: int,
    size_k: int,
    weights_padding_bytes: int,
) -> torch.Tensor:
    num_tokens = x.numel() // x.shape[-1]
    if num_tokens < M_THRESHOLD:
        # mirrors MarlinNvFp4LinearKernel.apply_weights
        return apply_fp4_marlin_linear(
            input=x,
            weight=marlin_weight,
            weight_scale=marlin_weight_scale,
            weight_global_scale=marlin_weight_global_scale,
            workspace=marlin_workspace,
            size_n=size_n,
            size_k=size_k,
            bias=None,
        )
    # mirrors CutlassNvFp4LinearKernel.apply_weights
    output_shape = [*x.shape[:-1], size_n]
    x_fp4, x_blockscale = scaled_fp4_quant(
        x,
        input_global_scale_inv,
        is_sf_swizzled_layout=True,
        backend="cutlass",
        padded_n=x.shape[-1] + weights_padding_bytes * 2,
    )
    out = cutlass_scaled_fp4_mm(
        x_fp4,
        cutlass_weight,
        x_blockscale,
        cutlass_weight_scale,
        alpha,
        x.dtype,
    )
    out = slice_nvfp4_output(out, size_n)
    return out.view(*output_shape)


def _hybrid_nvfp4_gemm_fake(
    x: torch.Tensor,
    marlin_weight: torch.Tensor,
    marlin_weight_scale: torch.Tensor,
    marlin_weight_global_scale: torch.Tensor,
    marlin_workspace: torch.Tensor,
    cutlass_weight: torch.Tensor,
    cutlass_weight_scale: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    alpha: torch.Tensor,
    size_n: int,
    size_k: int,
    weights_padding_bytes: int,
) -> torch.Tensor:
    return torch.empty(
        (*x.shape[:-1], size_n), dtype=x.dtype, device=x.device
    )


direct_register_custom_op(
    op_name="hybrid_nvfp4_gemm",
    op_func=_hybrid_nvfp4_gemm,
    mutates_args=["marlin_workspace"],
    fake_impl=_hybrid_nvfp4_gemm_fake,
)


class HybridNvFp4LinearKernel(NvFp4LinearKernel):
    """Marlin W4A16 for M < M_THRESHOLD, CUTLASS W4A4 otherwise."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        ok_c, why_c = CutlassNvFp4LinearKernel.is_supported(compute_capability)
        ok_m, why_m = MarlinNvFp4LinearKernel.is_supported(compute_capability)
        if ok_c and ok_m:
            return True, None
        return False, f"cutlass: {why_c}; marlin: {why_m}"

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def __init__(self, config: NvFp4LinearLayerConfig) -> None:
        super().__init__(config)
        self._cutlass = CutlassNvFp4LinearKernel(config)
        self._marlin = MarlinNvFp4LinearKernel(config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Marlin repack must read the original packed layout, and it mutates
        # weight / weight_scale / weight_global_scale in place — so it runs
        # first, on clones held by a shim module. CUTLASS then transforms the
        # layer's own tensors.
        shim = torch.nn.Module()
        shim.weight = torch.nn.Parameter(
            layer.weight.data.clone(), requires_grad=False
        )
        shim.weight_scale = torch.nn.Parameter(
            layer.weight_scale.data.clone(), requires_grad=False
        )
        shim.weight_global_scale = torch.nn.Parameter(
            layer.weight_global_scale.data.clone(), requires_grad=False
        )
        shim.output_size_per_partition = layer.output_size_per_partition
        shim.input_size_per_partition = layer.input_size_per_partition
        shim.params_dtype = layer.params_dtype
        self._marlin.process_weights_after_loading(shim)
        layer.marlin_shim = shim

        self._cutlass.process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shim = layer.marlin_shim
        out = torch.ops.vllm.hybrid_nvfp4_gemm(
            x,
            shim.weight,
            shim.weight_scale,
            shim.weight_global_scale,
            shim.workspace,
            layer.weight,
            layer.weight_scale,
            layer.input_global_scale_inv,
            layer.alpha,
            layer.output_size_per_partition,
            layer.input_size_per_partition,
            getattr(layer, "weights_padding_cols", 0),
        )
        if bias is not None:
            out = out + bias
        return out
