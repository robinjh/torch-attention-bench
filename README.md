![Torch Attention Benchmark](docs/cover.svg)

# PyTorch SDPA microbenchmark: RTX 5080 vs RTX 3080

## Research question
How much do attention backend, dtype and tensor shape change speed and transient allocation on two consumer GPUs? This is isolated scaled dot-product attention (SDPA), not full LLM throughput, memory bandwidth, power or gaming ranking.

Both machines used PyTorch 2.11.0+cu128; 5080 Python 3.12, 3080 Python 3.13 isolated venv. Same benchmark source SHA-256 verified after direct LAN transfer. Same CPU-seeded Q/K/V/gradient, causal attention, dropout 0, B=2, H=8, D=64, sequence lengths 128/512/1024/2048. FP32 and BF16, forced math and automatic backend, inference forward and forward+autograd gradient separately. TF32 explicitly disabled. CUDA events after warmups, five groups of ten calls per case, two complete rounds per GPU; table averages the two per-round medians. CPU profiler separately recorded the actual ATen operator: automatic selected efficient attention on both, **not FlashAttention**. Extra MiB is torch allocated peak above pre-call allocation, not total board VRAM/reserved memory.

```sh
python benchmark.py --out rtx5080.json
python benchmark.py --out rtx5080-repeat.json
# Repeat on 3080 as rtx3080.json / rtx3080-repeat.json
python verify_math.py
# On 3080, rename tiny-reference.json to tiny-reference-3080.json for aggregate validation
python validate.py
python large_grid.py --out large5080.json
# Repeat large_grid.py on 3080 as large3080.json
python validate_large.py
```

### Results at length 2048

| Mode | Dtype | Backend | RTX 5080 ms | RTX 3080 ms | 3080 / 5080 | Extra MiB (5080 / 3080) |
|---|---|---|---:|---:|---:|---:|
| forward | fp32 | math | 4.024 | 4.803 | 1.19 | 600.0 / 600.0 |
| forward | fp32 | auto | 0.755 | 1.327 | 1.76 | 8.0 / 8.0 |
| forward | bf16 | math | 4.589 | 5.479 | 1.19 | 624.0 / 624.0 |
| forward | bf16 | auto | 0.273 | 0.252 | 0.92 | 4.0 / 4.0 |
| forward_backward | fp32 | math | 8.299 | 10.226 | 1.23 | 1056.0 / 1056.0 |
| forward_backward | fp32 | auto | 3.333 | 5.132 | 1.54 | 48.4 / 48.4 |
| forward_backward | bf16 | math | 8.894 | 10.981 | 1.23 | 1052.0 / 1052.0 |
| forward_backward | bf16 | auto | 1.159 | 1.195 | 1.03 | 28.3 / 28.3 |

### Findings
- The 5080 had lower mean latency in 26/32 matched primary conditions. At length 2048, FP32 auto forward was 0.755 vs 1.327 ms; BF16 auto forward was 0.273 vs 0.252 ms (3080 slightly lower). BF16 auto forward+backward was near tied, 1.159 vs 1.195 ms.
- Same dtype BF16, the 5080 math-to-auto change at length 2048 was 4.589 to 0.273 ms (~16.8x), with 624.0 to 4.0 MiB extra allocation. Forward+backward changed 8.894 to 1.159 ms and 1052.0 to 28.3 MiB. This demonstrates the effect of the software backend, not raw generations of GPUs.
- All 128 primary records and 640 timing groups were validated. Largest measured relative L2 vs local FP32 math reference: FP32 1.45e-6; BF16 0.004802. Independent tiny CPU float64 manual softmax/mask reference passed output and gradient thresholds on both devices; perturbing future tokens did not change the protected prefix. This is a numerical smoke test, not model quality or training convergence equivalence.
- The Gemini design review pointed out the small attention grid, warm cache, clocks and host-dispatch confounds. A separate exploratory extension therefore uses 250 ms warmups, larger batch/head grids, length 4096, and cyclic reuse of four input sets vs a single hot input. Seven measured groups of ten. Not a strictly cold-cache benchmark; no locked clocks and only one extension round. All outputs checked finite and recorded backend.
### Larger BF16 automatic forward extension

| B x H | Length | Input reuse | 5080 ms | 3080 ms |
|---|---:|---|---:|---:|
| 2 x 8 | 2048 | hot | 0.281 | 0.251 |
| 2 x 8 | 2048 | rotate | 0.327 | 0.257 |
| 4 x 16 | 2048 | hot | 0.865 | 0.776 |
| 4 x 16 | 2048 | rotate | 0.861 | 0.781 |
| 4 x 16 | 4096 | hot | 3.214 | 2.878 |
| 4 x 16 | 4096 | rotate | 3.208 | 2.872 |
| 8 x 16 | 4096 | hot | 6.136 | 5.573 |
| 8 x 16 | 4096 | rotate | 6.204 | 5.573 |

The 3080 had lower medians on all eight matched extension conditions. For B=8,H=16,L=4096, hot 6.136 / 5.573 ms and rotating 6.204 / 5.573 ms (5080 / 3080). This **did not** support attributing the earlier counterintuitive result simply to the small grid or hot input. Kernel implementation, architecture-specific scheduling, clocks and host differences remain plausible, not verified causes. A profiler with SM occupancy, memory traffic and clock measurements would be required to explain the result. Do not extrapolate it to other backends, full-model throughput or hardware superiority.

All extension records (16) and 112 timing groups independently validated. Raw JSON, CSV summary, tiny reference, code, validators and Gemini method critique are retained. Short-case measurements can include dispatch gaps and warmup/boost variability; individual timing group means are not independent per-call samples. Both experiments use synthetic inputs; this public snapshot contains the benchmark code and recorded measurements.


## Publication scope
Personal educational home-lab project, AI-assisted implementation and verification. Results are limited to the stated experiments, not production guarantees. Original implementation and approved synthetic fixtures/aggregate measurements are published; private data and third-party model weights, binaries and media are not. Dependencies and upstream sources retain their own licenses. No open-source license is granted for the original code by this portfolio publication.

**Verification:** [local checks and limits](VERIFICATION.md).
