---
id: pre-turing-sparse-flash-attention-tile
name: Pre-Turing (Maxwell/Pascal) sparse Flash Attention on the FP32 tiled kernel
category: attention-kernels
secondary_categories:
  - model-specific
  - low-level-gpu
summary: Enable sparse KV-block skipping (use_sparse with ncols1=1/4/8, compact_mask, and an
  sm_52/sm_61 Q8_0-to-FP16 row converter) on llama.cpp's FP32 tiled Flash Attention path for
  pre-Turing NVIDIA GPUs that lack tensor-core MMA kernels. On GTX TITAN X (sm_52) serving
  Qwen4-35B-A3B at 53K context (n_kv_max=2051), it sped up attention kernels 3.13x-9.64x with
  1.1e-8 RMSE vs CPU FP32 and lifted 53K prefill +50-55% and decode +23-28%.
hardware:
  - "GTX TITAN X (Maxwell, sm_52)"
  - "3x GTX TITAN X (Maxwell, sm_52)"
  - "4x GTX TITAN X (Maxwell, sm_52)"
  - "Pascal (sm_61)"
hardware_features:
  - FP32 tiled Flash Attention (no MMA tensor cores)
  - sparse KV mask compaction (compact_mask)
  - Q8_0 to FP16 row conversion without __half2 (sm_52)
model_features:
  - Qwen Sparse Attention (QSA) with top-2048 active KV cells out of 53K-131K context
  - GQA head_dim 256
models:
  - Qwen4-35B-A3B
bottleneck: memory bandwidth
related:
  - qwen-sparse-attention-qsa
  - sparse-attention-tensor-core-prefill
  - split-kv-flash-decoding
  - sm70-volta-port-without-cp-async
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-10
    result: "GTX TITAN X (sm_52), Qwen4-35B-A3B UD-Q4_K_XL, kv=53248 n_kv_max=2051: kernel speedup
      8.44x (nb=1), 9.64x (nb=2), 4.62x (nb=4), 3.13x (nb=64), 1.1e-8 RMSE vs CPU FP32 across
      nb=1..128, 0 memcheck errors; 3-GPU 53K prefill 228.7-235.7 -> 352.7-357.2 tok/s (+50-55%),
      53K decode 33.0-35.2 -> 43.9-44.0 tok/s (+23-28%); 4-GPU live 16.5K-28.8K prefill 168.6 ->
      337.4-347.7 tok/s (2.0x), Sparse FA dropped to 7.21% of total runtime"
lineage:
  origin: "Original sm_52/sm_61 sparse-attention enablement on llama.cpp's fattn-tile.cuh FP32 tiled
    Flash Attention path, verified on 3x and 4x GTX TITAN X (GM200) hosts."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
---

## What it does

Sparse attention architectures such as Qwen4's QSA select a bounded active KV subset (for example, up to 2,051 active cells out of 53,248-131,072 cached positions) via a cheap indexer before running GQA attention. In `llama.cpp`, sparse KV skipping (`use_sparse`) was only wired through the Turing+ tensor-core MMA Flash Attention path, while pre-Turing NVIDIA GPUs (`sm_52` Maxwell and `sm_61` Pascal) fell back to the dense FP32 tiled kernel (`fattn-tile.cuh`) and scanned every KV block across the entire context.

This technique enables `use_sparse` on the FP32 tiled Flash Attention kernel (`ncols1 = 1, 4, 8`) with compacted sparse masks (`compact_mask`) and a pre-`sm_53` `Q8_0` `to_fp16_rows` converter, making long-context attention cost flat with respect to total context length on pre-Turing GPUs.

## How it works

1. **Sparse tile iteration (`use_sparse`):** Extend the FP32 tiled Flash Attention template in `fattn-tile.cuh` to accept the compacted sparse index/mask (`compact_mask`) for query tile widths `ncols1 = 1, 4, 8`. Instead of stepping `k_VKQ_0` across all `0 .. k_VKQ_max` KV blocks, each CTA iterates only over the selected non-empty KV blocks emitted by the sparse indexer.
2. **Pre-`sm_53` `Q8_0` row conversion:** On `sm_52` (no native FP16 arithmetic or `__half2` intrinsics), provide a scalar FP32-to-`half` conversion path for `Q8_0` `to_fp16_rows` so the sparse tile loader does not force a fallback to dense attention when `Q8_0` KV or sparse masks are active.
3. **Standalone verification against CPU FP32:** Validate every tile width (`nb = 1..128`) at `kv = 53,248, n_kv_max = 2,051` against a CPU FP32 reference and run `compute-sanitizer --tool memcheck` to confirm zero out-of-bounds mask reads and zero dropped cells.

## Why it fits the hardware and the model

Pre-Turing GPUs rely on the FP32 tiled Flash Attention kernel rather than `mma.sync`. At 53K context, scanning all 53,248 KV positions instead of ~2,051 selected cells multiplies KV DRAM traffic by ~26x, turning long-context prefill and decode attention into the dominant bottleneck on 336 GB/s GDDR5 cards. Skipping unselected KV tiles directly eliminates that wasted bandwidth without requiring tensor cores.

## Results

Measured on GTX TITAN X (`GM200`, `sm_52`, 336 GB/s GDDR5) running `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `f16` KV, `-sm layer`, `draft-mtp n_max=2`):

| Measurement | Dense FP32 tile (before) | Sparse FP32 tile (after) | Delta |
|---|---:|---:|---:|
| Kernel microbench `nb=1` (`kv=53248, n_kv_max=2051`) | 1.00x | **8.44x** | 8.44x faster |
| Kernel microbench `nb=2` | 1.00x | **9.64x** | 9.64x faster |
| Kernel microbench `nb=4` | 1.00x | **4.62x** | 4.62x faster |
| Kernel microbench `nb=64` | 1.00x | **3.13x** | 3.13x faster |
| 3-GPU 53K prefill (`Qwen4-35B-A3B`) | 228.7-235.7 tok/s | **352.7-357.2 tok/s** | +50-55% |
| 3-GPU 53K decode (`Qwen4-35B-A3B`) | 33.0-35.2 tok/s | **43.9-44.0 tok/s** | +23-28% |
| 4-GPU live 16.5K-28.8K prefill | 168.6 tok/s | **337.4-347.7 tok/s** | 2.0x |

Numerical parity vs CPU FP32 reference across `nb = 1..128` at `kv = 53,248`: **1.1e-8 RMSE** (~1 ULP), `0` dropped cells, `0` NaNs, `0` `compute-sanitizer --tool memcheck` errors. Profiling (`nvprof` at `d16384`) showed Sparse FA fell to **7.21%** of total runtime.

## Tradeoffs and pitfalls

- **Small logprob shifts on deep prompts are expected:** Comparing dense vs sparse FP32 attention on a 53K prompt showed up to ~0.163 nat single-token logprob differences at greedy near-ties because the summation order over selected KV blocks differs from dense left-to-right accumulation. A standalone CPU FP32 verifier (`1.1e-8` RMSE) is necessary to distinguish benign accumulation order differences from dropped KV cells.
- **Keep `ncols1` coverage aligned with speculative verify widths:** Covering `ncols1 = 1, 4, 8` avoids falling back to dense tiles during multi-slot (`-np 2`) or MTP verify batches (`n = 2..6`).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Porting sm_80 kernels to Volta sm_70 (dp4a, no cp.async/bf16)](<../low-level-gpu/sm70-volta-port-without-cp-async.md>)

<!-- END GENERATED REFERENCES -->
