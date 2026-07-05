# vllm-hybrid-nvfp4

M-dispatch NVFP4 linear kernel for vLLM on sm_120 (RTX PRO 6000 Blackwell):
**Marlin W4A16** for decode-sized batches (M < 128 tokens), **CUTLASS W4A4**
(native FP4 tensor cores) for prefill.

## Results

![Prefill throughput before/after](docs/prefill_prompt_processing.png)

Same GPU, same checkpoint, same vLLM build — the only change is routing
prefill-sized batches to the native-FP4 CUTLASS kernel instead of Marlin
dequant. Decode is unchanged (69-70 tok/s bs=1); the M-dispatch keeps Marlin
for small batches where it is 4x faster.

| Prompt | stock (Marlin) | hybrid plugin | speedup |
|---|---|---|---|
| 16k | ~5,700\* | **11,201 tok/s** | ~2.0x |
| 32k | 4,987 | **9,704 tok/s** | +95% |

\*interpolated between measured 6,009 @8k and 4,987 @32k.

Why a hybrid: the two stock NVFP4 kernels cross over around M=128 tokens on
sm_120 — neither wins both phases:

![Marlin vs CUTLASS crossover](docs/gemm_crossover.png)

![Stacked results](docs/prefill_before_after.png)

## Why

Measured on Qwen3.6-27B MLP shapes (gate_up 34816x5120, down 5120x17408):

| M | Marlin | CUTLASS W4A4 |
|---|--------|--------------|
| 1 | **0.025 ms** | 0.101 ms |
| 64 | 0.064 ms | **0.045 ms** |
| 16384 | 19.6 ms (299 TF) | **5.5 ms (1058 TF)** |

Neither stock kernel wins both phases; vLLM picks one per layer at load time.
This plugin holds both weight formats (~+1x FP4 weight VRAM) and dispatches on
token count.

## Install

```bash
/LINUX/Runtimes/vllm-cu130/bin/python -m pip install -e . --no-deps
```

## Use

Requires a W4A4-capable NVFP4 checkpoint (per-layer `quant_algo: NVFP4` with
`input_scale` tensors), e.g. `/LINUX/Models/nvidia/Qwen3.6-27B-NVFP4-W4A4`
(symlink variant of the stock NVIDIA checkpoint with flipped MLP quant algo).

```bash
vllm serve /LINUX/Models/nvidia/Qwen3.6-27B-NVFP4-W4A4 --quantization modelopt_hybrid ...
```

Opt-in only: without `--quantization modelopt_hybrid` the plugin changes
nothing. Threshold override: `HYBRID_NVFP4_M_THRESHOLD` (default 128).

## Notes

- Verified vLLM 0.23.0, torch 2.11 cu130. The kernel composes two stock vLLM
  kernels; no compiled code of its own.
- Upstream candidate: vLLM could do this dispatch natively in
  `init_nvfp4_linear_kernel`. If that lands, delete this package.
