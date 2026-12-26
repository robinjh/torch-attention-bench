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
