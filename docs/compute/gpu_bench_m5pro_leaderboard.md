# `twl-gpu-bench` Qualification Leaderboard — Apple M5 Pro

- **Backend:** `mlx` | **Vendor:** `apple-mlx` | **Hourly Rate:** `$0.00/hr`
- **Profiler:** `Instruments / Metal System Trace`

| Test | Description | Model | BS×Seq×Conc | Compiled | Throughput (tok/s) | Step (ms) | Peak Mem (GiB) | $/1B Tokens |
| ---- | ----------- | ----- | ----------- | -------- | ------------------ | --------- | -------------- | ----------- |
| `B01` | 10M baseline single job | `10m` | 32×256×1 | False | **79,584.5** | 102.9 | 2.01 | $0.00 |
| `B02` | 30M scaling single job | `30m` | 16×256×1 | False | **35,994.9** | 113.8 | 1.90 | $0.00 |
| `B03` | 125M larger model single job | `125m` | 8×256×1 | False | **11,973.9** | 171.0 | 2.56 | $0.00 |
| `B04-bs16` | 10M batch-size sweep (bs=16) | `10m` | 16×256×1 | False | **72,622.1** | 56.4 | 1.23 | $0.00 |
| `B04-bs32` | 10M batch-size sweep (bs=32) | `10m` | 32×256×1 | False | **76,878.7** | 106.6 | 2.01 | $0.00 |
| `B04-bs64` | 10M batch-size sweep (bs=64) | `10m` | 64×256×1 | False | **92,520.5** | 177.1 | 3.55 | $0.00 |
| `B05-x2` | 2 concurrent 10M models | `10m` | 16×256×2 | False | **75,237.8** | 108.9 | 1.31 | $0.00 |
| `B05-x4` | 4 concurrent 10M models | `10m` | 16×256×4 | False | **75,427.2** | 217.2 | 1.43 | $0.00 |
| `B06-eager` | 10M eager training | `10m` | 32×256×1 | False | **77,159.8** | 106.2 | 2.01 | $0.00 |
| `B06-compiled` | 10M compiled training | `10m` | 32×256×1 | True | **89,830.0** | 91.2 | 2.25 | $0.00 |
| `B07` | Vectorized 4x independent FFN blocks (horizontal fusion) | `10m-ffn-x4` | 16×128×4 | False | **2,480,826.7** | 3.3 | 0.07 | $0.00 |
