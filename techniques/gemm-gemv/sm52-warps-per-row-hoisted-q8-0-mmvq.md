---
id: sm52-warps-per-row-hoisted-q8-0-mmvq
name: Multi-warp-per-row (WPR) quantized MMVQ and 2-phase hoisted Q8_0 small-batch decode on sm_52
category: gemm-gemv
secondary_categories:
  - low-level-gpu
  - speculative
summary: Replace single-warp quantized MMVQ on pre-Pascal GPUs (sm_52) with multi-warp-per-row
  tiling (2w2r/4w2r/4w4r selected per quant type, e.g. Q8_0 (2,2) and Q6_K (4,4)) plus an __ldg
  hoisted single-token Q8_0 kernel (272.1 GB/s, 81% of 336 GB/s GDDR5 peak) and 2-phase
  batch_hoist for n=2..6 multi-slot / MTP verify steps (+31.7-34.2% at n=5..6). Also records
  that artificial __launch_bounds__ register caps (79->72 regs) regressed decode -7.7% by
  destroying load-hiding ILP.
hardware:
  - "GTX TITAN X (Maxwell, sm_52)"
  - "3x GTX TITAN X (Maxwell, sm_52)"
  - "4x GTX TITAN X (Maxwell, sm_52)"
hardware_features:
  - multi-warp-per-row CTA reduction (2-4 warps per row)
  - "__ldg read-only texture cache loads"
  - 2-phase hoisted weight/activation reuse for batch n=2..6
  - no hardware dp4a or cp.async (sm_52)
model_features:
  - quantized dense & MoE decode GEMVs (Q4_0 / Q4_K / Q6_K / Q8_0 / IQ3_XXS)
  - simultaneous 2-slot decode with MTP speculative verify (n=2..6)
models:
  - Qwen4-35B-A3B
  - Qwen3-Coder-30B-A3B
  - Qwen3-Coder-Next-80B-A3B
  - Gemma-4-26B-A4B
bottleneck: memory bandwidth
related:
  - q8-0-planar-dp4a-gemv
  - interleaved-small-batch-mmvq-per-arch-tables
  - multi-token-gemv-weight-reuse
  - launch-bounds-register-cap-occupancy
  - sm52-ptx-dp4a-and-hybrid-mmq
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-10
    result: "GTX TITAN X (sm_52): WPR alone +18.9% on Qwen3-Coder-30B-A3B Q4_K_M (44.00 -> 52.32
      tok/s, +23.7% with 2w2r), +30.1% on Coder-Next IQ3_XXS (24.65 -> 32.07; +36.2% w/ fast IQ
      signs), +33.1% on Gemma-4-26B (43.52 -> 57.94 w/ 4w4r); hoisted Q8_0 WPR +18.6% at n=1
      (272.1 GB/s) and 2-phase batch_hoist +31.7% at n=5 / +34.2% at n=6 across all 410 Qwen4
      Q8_0 calls; raising MMVQ_MAX_BATCH 4->6 jumped 2-slot simultaneous MTP decode 34.6 -> 65.2
      agg tok/s (+88.4%)"
  - project: "other:sm52-llama-cpp"
    status: rejected
    date: 2026-12-06
    result: "Forcing __launch_bounds__ register caps (Q8_0 79->72 regs, MoE <=64 regs) and
      halving rows-per-warp (4/2 -> 2/1) regressed decode -7.7% and -7.3% respectively despite
      STACK:0 by starving load-hiding ILP and doubling activation traffic"
lineage:
  origin: "Original multi-warp-per-row MMVQ, __ldg Q8_0 hoisting, and 2-phase small-batch
    hoist kernels implemented and profiled on GTX TITAN X (GM200, sm_52) in llama.cpp."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
---

## What it does

Stock `llama.cpp` quantized `MMVQ` assigns one warp per output row (or falls back to unoptimized paths on `sm_52`), which leaves GM200's 24 SMs under-parallelized on narrow matrices and forces repeated uncoalesced reads of `q8_1` activations during small-batch speculative verify (`n = 2..6`).

This technique introduces:

1. **Per-quant multi-warp-per-row (WPR) tiling:** Assign `W` warps per `R` rows (`2w2r`, `4w2r`, `4w4r`), with quant-specific defaults (`Q8_0` at `(2, 2)`, `Q6_K` at `(4, 4)`), and extend `MMVQ_MAX_BATCH` from 4 to 6 so two concurrent `-np 2` slots with `draft-mtp n_max=2` (`3 + 3 = 6` tokens) stay on the fast MMVQ path instead of falling back to slow prefill GEMMs.
2. **`__ldg`-hoisted single-token `Q8_0` (`n = 1`):** Hoist `Q8_0` block loads and scale multiplies through read-only `__ldg` loads to reduce address-calculation overhead and saturate GM200 GDDR5 bandwidth (`272.1 GB/s`, 81% of theoretical 336 GB/s peak).
3. **2-phase `batch_hoist` (`n = 2..6`):** Load each `Q8_0` weight block once, unpack into registers, and accumulate across all `n` token activations in a single pass (`n = 2..4` gated to `nrows_x <= 512`; `n = 5..6` unconditional).

## How it works

- **Warp tiling:** Each CTA splits the K-dimension across `W` warps working on `R` shared output rows, accumulating partial sums per warp and merging across the `W` warps in shared memory at the epilogue. Because `R` rows share the same `q8_1` activation vectors loaded into registers, activation DRAM reads drop by `R`x.
- **2-phase `batch_hoist` for `Q8_0`:** For `n = 5..6` tokens, Phase 1 loads and unpacks the `Q8_0` weight block once into registers and Phase 2 executes all `n` `dp4a` accumulations against the per-token `q8_1` inputs before moving to the next K-tile. Gating `n = 2..4` to `nrows_x <= 512` prevents register-pressure stalls on tall matrices (such as the 248K-row LM head) where standard WPR has ample block parallelism.
- **Verification discipline:** Batched `llama-perplexity -c 2048` does **not** exercise MMVQ (chunks run as mat-mat products). Decode-path verification must use `b = 1` or server-level per-token logprobs (`temp = 0`) against stock `WPR=0`.

## Why it fits the hardware and the model

On `Qwen4-35B-A3B`, `nvprof` showed `wpr` MMVQ accounts for **66.0%** of decode kernel time. Without `MMVQ_MAX_BATCH=6`, serving two concurrent coding agents with 2-token MTP speculation (`3 + 3 = 6` tokens/step) fell off MMVQ into a slower path and halved aggregate throughput.

## Results

Measured on GTX TITAN X (`GM200`, `sm_52`, 336 GB/s GDDR5):

| Workload / Kernel | Baseline | With WPR / Hoist | Delta |
|---|---:|---:|---:|
| `Qwen3-Coder-30B-A3B` `Q4_K_M` (2-GPU) | 44.00 tok/s | **52.32 tok/s** (`4w2r`) / **53.64** (`2w2r`) | +18.9% / +23.7% |
| `Qwen3-Coder-Next-80B` `IQ3_XXS` (3-GPU) | 24.65 tok/s | **32.07 tok/s** (`33.57` w/ fast IQ signs) | +30.1% / +36.2% |
| `Gemma-4-26B-A4B` `QAT` (2-GPU, hot) | 43.52 tok/s | **57.94 tok/s** (`4w4r`) | +33.1% |
| `Qwen4` 410 `Q8_0` calls (`n=1`, `Q8_0_HOIST=1`) | 229.4 GB/s | **272.1 GB/s** | **+18.6%** |
| `Qwen4` 410 `Q8_0` calls (`n=5` / `n=6`, `batch_hoist`) | 1.00x | **1.317x / 1.342x** | **+31.7% / +34.2%** |
| `Qwen4` live 2-slot simultaneous MTP (`MB=4 -> MB=6`) | 34.6 agg tok/s | **65.2 agg tok/s** | **+88.4%** |

## Tradeoffs and pitfalls

- **Do not cap registers with `__launch_bounds__` on GM200 MMVQ:** Tightening `Q8_0 wpr_batch` from 79 to 72 registers (`minBlocks=7`) and MoE kernels to <=64 registers (`minBlocks=5`) compiled cleanly with `STACK:0`, yet **regressed end-to-end decode by -7.7%** (`60.0 -> 55.7` short, `46.6 -> 43.2` @ 3.5K). Raising theoretical occupancy by starving load-hiding ILP is a net loss on Maxwell.
- **Do not halve `rpw` to raise occupancy:** Dropping `rpw` from `4/2` to `2/1` (`126 -> 64` regs) cut `q8_1` reuse in half, doubled grid launch overhead, and **regressed decode by -7.3%**.
- **Never substitute `block_q8_1::ds.y` for per-sub-block minimums:** Approximating sub-block `m[i]` with the 32-element `ds.y` sum shifted output logprobs by `0.164 nat` and regressed throughput `-10.9%`.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Planar repacked Q8_0 decode GEMV with int8 activations and dp4a](<./q8-0-planar-dp4a-gemv.md>)
- [Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables](<./interleaved-small-batch-mmvq-per-arch-tables.md>)
- [Multi-token GEMV that reads each weight once for all verify tokens](<./multi-token-gemv-weight-reuse.md>)
- [Register caps and smaller per-warp work to raise occupancy class](<../low-level-gpu/launch-bounds-register-cap-occupancy.md>)
- [8-instruction inline PTX dp4a emulation and hybrid MMQ/cuBLAS dispatch on sm_52](<../low-level-gpu/sm52-ptx-dp4a-and-hybrid-mmq.md>)

<!-- END GENERATED REFERENCES -->
