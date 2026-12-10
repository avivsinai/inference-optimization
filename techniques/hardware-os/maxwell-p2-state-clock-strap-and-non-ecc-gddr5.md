---
id: maxwell-p2-state-clock-strap-and-non-ecc-gddr5
name: Maxwell P2 compute clock strap unlock, non-ECC GDDR5 bit-flip gate, and sm_52 serving negatives
category: hardware-os
secondary_categories:
  - methodology
  - numerics
summary: Under CUDA compute load, Maxwell GM200 silently drops GDDR5 from P0 (3,505 MHz) to P2
  (3,304 MHz, -6% bandwidth), causing naive memory overclock offsets to over-step on P2 voltage
  and crash; locking application clocks to P0 (nvidia-smi -ac 3505,1392) recovers bandwidth
  safely. Separately, an 8-point Core vs GDDR5 bisect proved non-ECC GDDR5 overclocking (+250
  MHz) passed 787.5 GB memtest_vulkan and 3.5K prompts yet caused silent bit-flips at 53K hot
  context, while CUDA graphs were neutral/negative on sm_52 and mmap MAP_POPULATE collapsed to
  0.36 MB/s on queue_depth=1 SATA SSDs (fixed via direct I/O).
hardware:
  - "GTX TITAN X (Maxwell, sm_52)"
  - "3x GTX TITAN X (Maxwell, sm_52)"
  - "4x GTX TITAN X (Maxwell, sm_52)"
hardware_features:
  - CUDA P2 memory clock strap (3,304 MHz vs P0 3,505 MHz)
  - nvidia-smi -ac application clock lock
  - non-ECC GDDR5 silent bit-flip behavior at elevated temperature
  - PCIe MaxReadReq 4096B and Relaxed Ordering
  - O_DIRECT model loading (-lm dio) vs mmap MAP_POPULATE
model_features:
  - 53K long-context deterministic logprob verification
  - multi-GPU pipeline-parallel decode with MTP speculation
models:
  - Qwen4-35B-A3B
  - Gemma-4-31B
  - Qwen3-Coder-30B-A3B
bottleneck: memory bandwidth
related:
  - gpu-clock-locking-during-decode
  - gpu-power-cap-software-fan-curve
  - gpu-power-cap-throttles-microbenchmarks
  - sm52-ptx-dp4a-and-hybrid-mmq
projects:
  - project: "other:sm52-llama-cpp"
    status: adopted
    date: 2026-12-07
    result: "GTX TITAN X (sm_52): nvidia-smi -ac 3505,1392 unlocked P0 (3,505 MHz) without Xorg
      or vBIOS flash (+1.55 tok/s over P2 on Coder-30B); binned Core-only OC at stock 3,505 MHz
      GDDR5 (+85/+75/+100 MHz 3-GPU, +125/+115/+125/+100 MHz 4-GPU) passed 17-digit bit-exact
      53K verification across both hosts; -lm dio fixed queue_depth=1 SATA mmap stall (0.36 ->
      380 MB/s)"
  - project: "other:sm52-llama-cpp"
    status: rejected
    date: 2026-12-07
    result: "Non-ECC GDDR5 +250 MHz (3,758 MHz) passed 787.5 GB memtest_vulkan (0 errs) and 3.5K
      prompts but silently flipped bits at 53K hot (74 C, 0.02 nat drift) — permanently retired;
      CUDA_GRAPHS=1 captured cleanly (64 reuses) on 3-GPU Qwen4-35B-A3B but regressed -1.1 tok/s
      (45.5 vs 46.6 tok/s) due to pre-Ampere O(n) launch and MTP realloc overhead"
lineage:
  origin: "Original multi-GPU Maxwell GM200 hardware characterization, 8-point Core vs GDDR5
    bisect, and negative-result verification on 3x and 4x GTX TITAN X hosts."
  credit:
    - "Aviv Sinai (@avivsinai)"
  confidence: high
  source_urls:
    - "https://github.com/ggml-org/llama.cpp"
    - "https://github.com/avivsinai/llama.cpp"
---

## What it does

Tuning older multi-GPU NVIDIA Maxwell (`GM200`) workstations for 24/7 long-context LLM serving hits four hardware and OS traps that standard short benchmarks miss:

1. **P2 compute memory strap:** NVIDIA drivers drop `GM200` memory from `3,505 MHz` (P0) to `3,304 MHz` (P2, `-6%` bandwidth) as soon as a CUDA context starts. Applying a Coolbits `+400 MHz` offset on top of P2 actually requests a `+601 MHz` step at P2 voltage and crashes immediately. Locking application clocks to P0 (`nvidia-smi -ac 3505,1392`) recovers the full `3,505 MHz` memory clock without Xorg hacks or vBIOS flashing.
2. **Non-ECC GDDR5 silent bit-flip gate:** Consumer `GTX TITAN X` cards have non-ECC GDDR5. An 8-point separated Core (`{+0, +100, +150, +200}`) x Memory (`{+0, +250, +500}`) bisect using 17-digit deterministic logprobs at 3.5K and 53K context proved that `+250 MHz` GDDR5 (`3,758 MHz`) passed **85 iterations / 787.5 GB of `memtest_vulkan` with 0 errors** and passed 3.5K prompts, yet silently flipped bits under 53K steady-state heat (`74 C`, `0.02 nat` drift). Keeping stock `3,505 MHz` GDDR5 and binning Core-only clocks per card eliminated all drift and achieved 17-digit bit-exact agreement across 3-GPU and 4-GPU hosts.
3. **CUDA Graphs negative result on `sm_52`:** Enabling `GGML_CUDA_ENABLE_GRAPHS=1` captured and replayed cleanly (64 graph reuses) on `Qwen4-35B-A3B` with `draft-mtp`, yet regressed decode by `-1.1 tok/s` (`45.5` vs `46.6 tok/s`) because pre-Ampere drivers pay `O(n)` host launch/update cost and MTP verification triggers frequent graph rebuilds.
4. **`mmap` + `MAP_POPULATE` collapse on `queue_depth=1` SSDs:** On a SATA SSD running with `libata.force=noncq` (`queue_depth=1`), `llama.cpp`'s default `mmap` fault path read a 13.27 GiB model at **0.36 MB/s** (stalling for hours in `filemap_fault` issuing synchronous 4 KiB page faults). Switching to direct I/O (`-lm dio`) restored full sequential throughput (**380 MB/s**).

## How it works

1. **Clock and PCIe tuning:** Apply `nvidia-smi -pm 1`, `nvidia-smi -ac 3505,1392` (P0 strap), `NVreg_EnablePCIERelaxedOrderingMode=1`, and `setpci CAP_EXP+8.w=5000:7000` (`MaxReadReq=4096B` — note that probing the PCIe capability offset symbolically avoids hardcoding offset `0x78`, which left GPUs stuck at `512 B` on X99 boards).
2. **Stability gate for non-ECC GPUs:** Do not trust short `llama-bench` runs or synthetic VRAM testers (`memtest_vulkan`) alone when tuning non-ECC GPUs. Gate every clock step with **consecutive back-to-back 53K-token greedy prompts** at hot steady-state temperature (`74-81 C`) checking exact 17-digit token/logprob agreement against stock clocks.
3. **Storage loader:** Pass `-lm dio` on `queue_depth=1` SATA drives, or move hot model weights to PCIe Gen3 x4 NVMe (`scheduler=none`, `nr_requests=1023`, `read_ahead_kb=1024`), which cut `Qwen4-35B-A3B` cold load from `49-52 s` (enterprise SATA) to `9.0-10.9 s` (`4.8x` faster).

## Why it fits the hardware and the model

Because `r10`-era `Qwen4-35B-A3B` on `sm_52` was 62-77% ALU/issue-bound, `+14.2%` GDDR5 clock gave only `+2.5%` decode while introducing silent bit-flips, whereas `+8.5%` Core clock delivered `+5.1-6.4%` decode with zero memory corruption. Verifying both axes separately prevented trading silent long-context corruption for negligible speed.

## Results

| Change / Experiment (GTX TITAN X `sm_52`) | Outcome | Measured Result |
|---|---|---|
| `nvidia-smi -ac 3505,1392` (P2 -> P0) | **Adopted** | +1.55 tok/s on `Coder-30B`, restores full 3,505 MHz GDDR5 without Xorg/vBIOS flash |
| Core-only binned OC at stock 3,505 MHz GDDR5 | **Adopted** | `+100/+0` lifted `Qwen4` 3.5K decode `43.3 -> 45.5 tok/s`; 17-digit bit-exact across 3-GPU & 4-GPU 53K runs |
| Non-ECC GDDR5 `+250 MHz` (`3,758 MHz`) | **Rejected** | Passed `memtest_vulkan` (787.5 GB, 0 errs) & 3.5K, but drifted `0.02 nat` on 53K @ 74 C |
| `GGML_CUDA_ENABLE_GRAPHS=1` on `sm_52` | **Rejected** | Captured cleanly (64 reuses), regressed `-1.1 tok/s` (`45.5` vs `46.6 tok/s`) on `Qwen4` + MTP |
| `-lm dio` on `queue_depth=1` SATA SSD | **Adopted** | Model read `0.36 MB/s` (`mmap` fault stall) -> `380 MB/s` (`O_DIRECT`) |

## Tradeoffs and pitfalls

- **Synthetic VRAM testers miss thermal/bus-stress bit-flips:** `memtest_vulkan` does not reproduce simultaneous high-ALU + high-GDDR5 + PCIe P2P heat soak. Always gate non-ECC overclocks with long-context deterministic inference at steady-state temperature.
- **Re-bin Core OC after major kernel optimizations:** Raising sustained ALU utilization (e.g., enabling PTX-`dp4a` MMQ) lowers the stable Core offset ceiling by 25-30 MHz under long prefill load.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [ggml-org/llama.cpp](<https://github.com/ggml-org/llama.cpp>)
- [avivsinai/llama.cpp](<https://github.com/avivsinai/llama.cpp>)

## Related techniques

- [Lock GPU clocks during bursty latency-bound decode](<./gpu-clock-locking-during-decode.md>)
- [GPU power cap plus NVML software fan curve to stop GDDR6X thermal slowdown](<./gpu-power-cap-software-fan-curve.md>)
- [GPU power cap throttles back-to-back microbenchmarks](<../methodology/gpu-power-cap-throttles-microbenchmarks.md>)
- [8-instruction inline PTX dp4a emulation and hybrid MMQ/cuBLAS dispatch on sm_52](<../low-level-gpu/sm52-ptx-dp4a-and-hybrid-mmq.md>)

<!-- END GENERATED REFERENCES -->
