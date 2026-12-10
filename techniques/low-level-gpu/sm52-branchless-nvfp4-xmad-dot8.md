---
id: sm52-branchless-nvfp4-xmad-dot8
name: Branchless IEEE-754 ue4m3 decode, XMAD dot8, and unsigned Q3_K/Q6_K sign-extend on sm_52
category: low-level-gpu
secondary_categories:
  - gemm-gemv
  - numerics
summary: Replace software __nv_fp8_e4m3 conversions (which emit 42 SSY/SYNC divergence
  instructions per kernel on sm_52) with branchless IEEE-754 bit manipulation (0/256 HW diffs)
  and mad.wide.s16 direct XMAD.S16.S16 dot8 accumulation (0/4.19M HW diffs), cutting NVFP4
  kernel time -16.0% on GTX TITAN X. Also records an unsigned uint32_t 1-dp4a sign-extend for
  Q3_K/Q6_K (+3.7-6.0% decode) after signed-int arithmetic triggered nvcc -O3 UB on sm_52.
hardware:
  - "GTX TITAN X (Maxwell, sm_52)"
  - "2x GTX TITAN X (Maxwell, sm_52)"
  - "3x GTX TITAN X (Maxwell, sm_52)"
hardware_features:
  - branchless IEEE-754 E4M3-to-FP32 bit unpack
  - inline PTX mad.wide.s16 (XMAD.S16.S16)
  - unsigned uint32_t bit-exact sign extension (avoiding nvcc signed-overflow UB)
model_features:
  - NVFP4 / E4M3 micro-scaled weights
  - Q3_K and Q6_K quantized weights
models:
  - Inkling-2-Mini
  - Qwen3-Coder-Next-80B-A3B
  - Gemma-4-26B-A4B
bottleneck: compute
related:
  - nvfp4-dp4a-integer-gemv
  - sm52-ptx-dp4a-and-hybrid-mmq
  - sm52-warps-per-row-hoisted-q8-0-mmvq
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-06
    result: "GTX TITAN X (sm_52), Inkling-2-Mini UD-Q4_K_XL (2-GPU): NVFP4 kernel time 392.8 ->
      330.2 ms (-16.0%, 139.5 -> 117.3 us/call), 0 SSY/SYNC, 0/256 ue4m3 HW diffs, 0/4.19M dot8
      HW diffs; raw decode 23.70 -> 24.86 tok/s (31.94 tok/s w/ DSpark n=2); unsigned uint32_t
      1-dp4a Q3_K/Q6_K passed 0/16384 Q6_K and 0/2048 Q3_K HW checks and added +3.7% on
      Coder-Next 80B (33.57 -> 34.81 tok/s) and +6.0% on Gemma-4-26B (57.94 -> 61.42 tok/s)"
lineage:
  origin: "Original sm_52 branchless NVFP4 scale decoding, XMAD dot8, and unsigned Q3_K/Q6_K
    vecdotq kernels verified via exhaustive hardware probes on GTX TITAN X (GM200)."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
---

## What it does

On pre-Ada GPUs without hardware FP8 conversion instructions (such as Maxwell `sm_52`), CUDA's software `__nv_fp8_e4m3` helper expands into deeply branched code that emits **42 `SSY`/`SYNC` warp-convergence instructions** inside inner `NVFP4` GEMV loops and balloons into 32-bit `XMAD` spills. Separately, packing signed `Q3_K`/`Q6_K` 6-bit or 3-bit sub-byte subtractions into a single `dp4a` using signed `int32_t` arithmetic can trigger silent compiler UB under `nvcc -O3 -arch=sm_52`.

This technique replaces both paths with branchless, compiler-safe integer sequences verified exhaustively on GM200 hardware.

## How it works

1. **Branchless `sm52_ue4m3_to_fp32`:** Decode an unsigned E4M3 scale byte directly into an IEEE-754 FP32 bit pattern using integer shifts, masks, and a single subnormal correction without conditional branches (`0` `SSY`/`SYNC` instructions emitted). Verified against reference FP8 conversion across all **256 / 256** byte inputs on GM200 (`0` diffs).
2. **Direct `mad.wide.s16` `dot8`:** Accumulate 8-element `NVFP4` weight-activation products via inline-PTX `mad.wide.s16` (`XMAD.S16.S16`) instead of generic 32-bit multiplies that spill on `sm_52`. Verified across **4,194,304** combinations on GM200 (`0` diffs).
3. **Unsigned `uint32_t` 1-`dp4a` sign-extend for `Q3_K`/`Q6_K`:** Perform packed byte-lane bias subtraction and mask assembly strictly in `uint32_t` (reinterpreting to `int32_t` only at the `dp4a` operand boundary). Verified exhaustively on GM200 across **16,384 / 16,384** `Q6_K` states and **2,048 / 2,048** `Q3_K` states (`0` errors).

## Why it fits the hardware and the model

Profiling (`nvprof`) on 2-GPU `Inkling-2-Mini` (`UD-Q4_K_XL`) showed `NVFP4` kernels consumed **31.2%** of decode time (`392.8 ms` total, `139.5 us/call`) while live `nvidia-smi dmon` showed **99% SM utilization and only 15-21% memory bus utilization** — proving the bottleneck was scalar software FP8 conversion and warp divergence rather than GDDR5 bandwidth.

## Results

Measured on GTX TITAN X (`GM200`, `sm_52`):

| Model / Kernel | Before | After | Delta |
|---|---:|---:|---:|
| `NVFP4` kernel total / per-call (`Inkling-2-Mini`) | 392.8 ms / 139.5 us | **330.2 ms / 117.3 us** | **-16.0%** (0 `SSY`/`SYNC`) |
| `Inkling-2-Mini` raw decode (2-GPU) | 23.70 tok/s | **24.86 tok/s** (`31.94` w/ DSpark `n=2`) | **+4.9%** |
| `Qwen3-Coder-Next-80B` `IQ3_XXS` (`Q3_K`/`Q6_K` `uint32_t`) | 33.57 tok/s | **34.81 tok/s** | **+3.7%** |
| `Gemma-4-26B-A4B` (`Q3_K`/`Q6_K` `uint32_t`) | 57.94 tok/s | **61.42 tok/s** | **+6.0%** |

## Tradeoffs and pitfalls

- **Signed `int32_t` packed-byte UB trap on `nvcc -O3 -arch=sm_52`:** An initial implementation of the 1-`dp4a` `Q6_K` bias subtraction using signed `int` (`0x20202020 * 7`) compiled without warnings and looked plausible in source, yet produced **32 / 64 hardware errors** on GM200 due to signed-overflow optimization in `nvcc -O3`. Switching the packed lane arithmetic to `uint32_t` eliminated all errors (`0 / 16,384`). Always run an exhaustive on-device hardware probe for packed bit-twiddling kernels.
- **CUDA Graphs gave zero gain on compute-bound `NVFP4` decode:** When SM utilization is 99% and memory utilization is 15-21%, CUDA graph capture adds no speedup; fix kernel ALU/divergence first.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [NVFP4 decode GEMV via integer dp4a (E2M1 x 2 as exact int8)](<../gemm-gemv/nvfp4-dp4a-integer-gemv.md>)
- [8-instruction inline PTX dp4a emulation and hybrid MMQ/cuBLAS dispatch on sm_52](<./sm52-ptx-dp4a-and-hybrid-mmq.md>)
- [Multi-warp-per-row (WPR) quantized MMVQ and 2-phase hoisted Q8_0 small-batch decode on sm_52](<../gemm-gemv/sm52-warps-per-row-hoisted-q8-0-mmvq.md>)

<!-- END GENERATED REFERENCES -->
