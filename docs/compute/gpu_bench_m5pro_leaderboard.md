# `twl-gpu-bench` v2 Qualification Leaderboard — Apple M5 Pro

- **Backend:** `mlx` | **Vendor:** `apple-mlx` | **Hourly Rate:** `$0.00/hr` | **Profiler:** `Instruments / Metal System Trace`

| Test | Description | Params/Model | BS×Seq×Conc | Steps | Throughput (tok/s) | Peak Mem (GiB) | $/1B Tokens |
| ---- | ----------- | ------------ | ----------- | ----- | ------------------ | -------------- | ----------- |
| `B01` | 10M baseline single job | 10,130,688 | 32×256×1 | 31 | **125,161.7** | 2.01 | $0.00 |
| `B02` | 30M scaling single job | 29,699,712 | 16×256×1 | 26 | **53,034.1** | 1.90 | $0.00 |
| `B03` | 125M larger model single job | 124,281,600 | 8×256×1 | 18 | **17,607.7** | 2.56 | $0.00 |
| `B04-bs16` | 10M batch-size sweep (bs=16) | 10,130,688 | 16×256×1 | 61 | **124,185.4** | 1.23 | $0.00 |
| `B04-bs32` | 10M batch-size sweep (bs=32) | 10,130,688 | 32×256×1 | 32 | **130,063.0** | 2.01 | $0.00 |
| `B04-bs64` | 10M batch-size sweep (bs=64) | 10,130,688 | 64×256×1 | 17 | **132,282.4** | 3.55 | $0.00 |
| `B05-proc-x2` | 2 true OS concurrent 10M processes | 10,130,688 | 16×256×2 | 44 | **92,491.2** | 2.46 | $0.00 |
| `B05-proc-x4` | 4 true OS concurrent 10M processes | 10,130,688 | 16×256×4 | 32 | **108,869.0** | 4.93 | $0.00 |
| `B06-eager` | 10M eager training | 10,130,688 | 32×256×1 | 32 | **128,830.1** | 2.01 | $0.00 |
| `B06-compiled` | 10M compiled training | 10,130,688 | 32×256×1 | 36 | **145,703.3** | 2.25 | $0.00 |
| `B07-full10m-x2` | Horizontally fused 2x FULL 10M Transformer LMs (CE + AdamW) | 10,130,688 | 16×128×2 | 60 | **122,873.9** | 1.28 | $0.00 |
| `B07-full10m-x4` | Horizontally fused 4x FULL 10M Transformer LMs (CE + AdamW) | 10,130,688 | 16×128×4 | 30 | **121,572.2** | 2.26 | $0.00 |
