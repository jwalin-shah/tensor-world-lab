# Compute Readiness & GPU Budget Proposal (WS11, Milestone Item #10)

> **Authorization Boundary:** No cloud GPUs have been provisioned and **$0.00** of paid compute has been spent. Any paid workload requires explicit Research Director authorization.

---

## 1. Local Hardware Audit (Verified Live)

| Property | Measured Local Value |
| -------- | -------------------- |
| Machine | Apple M5 Pro (`arm64`) |
| Unified Memory | 48 GiB (51,539,607,552 bytes) |
| OS | macOS 27.0 (Build 26A428) |
| Python | 3.14.7 (`/opt/homebrew/bin/python3`) |
| PyTorch | `2.12.1` (`torch.backends.mps.is_available() == True`) |
| NumPy / SciPy / NetworkX | `2.5.0` / `1.18.0` / `3.6.1` |
| MLX | **Not installed** (installable via `uv pip install mlx` when needed for Apple-native MLX experiments) |
| `doctl` (DigitalOcean CLI) | **Not installed** (`brew install doctl` required before automated DO billing/droplet checks) |
| `gh` CLI | Installed & authenticated (`jwalin-shah`) |

## 2. Backend Readiness Matrix

| Backend | Status | Best Use Case in Tensor World Lab | Known Caveats |
| ------- | ------ | --------------------------------- | ------------- |
| **CPU (Apple M5 Pro)** | **Ready & Verified** | Exact Tensor Logic, Z2 prover, tiny GNNs (<100k params), deterministic CI & unit tests (`RUN-001`: 3.9s) | Slower for >5M param dense matmuls |
| **Apple MPS (Metal)** | **Ready (`mps=True`)** | Small-to-medium neural models (1M–100M params), TRM/BDH/JEPA prototypes, 48 GB unified memory | No native `float64` on MPS; some ops fall back to CPU; deterministic guarantees are weaker than CPU |
| **Apple MLX** | Optional (not installed) | Fast unified-memory training & inference for custom tiny Transformers/recurrent models on M5 Pro | Separate API from PyTorch; only adopt where MPS underperforms |
| **CUDA (Cloud)** | Config-ready (`--device cuda`) | Multi-seed confirmatory sweeps, V-JEPA / larger world-model runs, >100M param training | Requires explicit authorization + cost cap |
| **DigitalOcean GPU** | **Pending credit/CLI verification** | Burst CUDA training if active DO credits exist | `doctl` not yet installed; credit expiry must be verified manually or via `doctl billing-history` |

## 3. Minimum Viable Training Sizes (from Local Smoke Tests)

- **Milestone 1 Baseline (`RUN-001`, `RecurrentGraphReasoner`, 12.7k params):**
  - 400 train / 100 val / 300 test graphs, 25 epochs: **3.90 seconds on CPU**, peak RAM <250 MB.
- **Next-Wave Tiny Recursive / BDH / Associative Memory Prototypes (0.5M–7M params):**
  - Fully runnable locally on **Apple M5 Pro MPS (48 GB)** at $0 marginal cost.
  - Cloud GPUs should **not** be used until a model has passed a deterministic local smoke test on CPU/MPS and has a locked confirmatory config.

## 4. DigitalOcean GPU Pricing Reference & Budget Proposal (For Director Approval)

Verified on-demand DigitalOcean GPU Droplet rates (subject to change; confirm on `digitalocean.com/pricing/gpu-droplets` before any launch):
- **NVIDIA RTX 4000 Ada (20 GB):** `$0.76 / hr`
- **NVIDIA RTX 6000 Ada / L40S (48 GB):** `$1.57 / hr`
- **AMD Instinct MI300X (192 GB):** `$2.59 / hr`
- **NVIDIA HGX H100 (80 GB):** `$4.41 / hr`
- **Critical Billing Guardrail:** Billed per second (5-min minimum), and **powered-off droplets still accrue full charges**—droplets MUST be **destroyed** immediately after checkpointing to stop billing.

| Tier | Environment | Scope | Cost Estimate | Hard Guardrails |
| ---- | ----------- | ----- | ------------- | --------------- |
| **Tier 0 (Default)** | Local M5 Pro CPU/MPS | All WS01–WS12 smoke tests, exact baselines, <50M param neural experiments, education | **$0** | Deterministic seeds, `<30 min` per smoke run |
| **Tier 1 (Free / Credits)** | DigitalOcean GPU (if active credits verified) / Colab / Kaggle | Multi-seed confirmatory runs (5–10 seeds) for WS03 (BDH/TRM) & WS06 (JEPA) | **$0 out-of-pocket** (credits only) | Verify credit balance & expiry first; auto-destroy timer (`<= 2h`), checkpoint every epoch |
| **Tier 2 (Paid Cloud)** | On-demand single GPU (RTX 4000 Ada `$0.76/hr` or L40S `$1.57/hr`) | Only if Tier 0 & Tier 1 cannot fit a confirmatory WS06/WS09 run | **Capped at $25 / batch** (requires explicit Director sign-off) | Mandatory pre-run cost estimate, max-runtime destroy killswitch, teardown verification |

## 5. Immediate Action Items Before Any Cloud Spend

1. Verify DigitalOcean credit balance and expiry date in the DO Billing console (or install `doctl` and run `doctl balance get`).
2. Keep all Milestone 1 & Batch 2 experiments on local Apple M5 Pro CPU/MPS (`$0`).
3. Add an MPS vs. CPU throughput & numerical-parity benchmark script in `WS11` (`WP-010`).
