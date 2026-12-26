# Section 7: DigitalOcean Readiness, Deployment & Measured Cost Estimate

> **Authorization Boundary:** Zero DigitalOcean droplets have been provisioned, zero credits have been spent, and no paid workloads have been launched. Any GPU launch requires explicit HomeBase/Bridge authorization.

## 1. Live Infrastructure & Credit Audit Status (Verified via Infisical Read-Only GET)
- **Credential Path:** `infisical run --env=dev --path=/providers/digitalocean` (in-memory injection only; zero keys written to disk or git).
- **Active Droplets:** `0` running (`droplet_limit: 10`, `status: active`).
- **Billing & Credits Finding (BLOCKER):**
  - `account_balance` / `balance_due`: **`$0.83` (`PAST_DUE` invoice from June 2026)**; `month_to_date_usage: $0.00`, `is_trial: false`.
  - No active promotional credit balance is visible on this team via `/v2/customers/my/balance` (verify in DO Billing UI if credits were applied to another team, and clear the `$0.83` past-due invoice before any GPU launch).
- **Live Available Single-GPU Slugs (Verified via `/v2/sizes`):**
  - `gpu-4000adax1-20gb` (RTX 4000 Ada 20 GB, 8 vCPU, 32 GB RAM): **`$0.76/hr`** — open in `tor1`
  - `gpu-6000adax1-48gb` (RTX 6000 Ada 48 GB, 8 vCPU, 64 GB RAM): **`$1.57/hr`** — open in `tor1`
  - `gpu-l40sx1-48gb` (L40S 48 GB): `$1.57/hr` — currently `0` regions with open capacity
  - `gpu-h100x1-80gb` (H100 80 GB, 20 vCPU, 240 GB RAM): **`$4.41/hr`** — open in `ams3`, `nyc2`
  - `gpu-h200x1-141gb` (H200 141 GB, 24 vCPU, 240 GB RAM): **`$4.47/hr`** — open in `atl1`, `nyc2`

## 2. Measured Local Apple M5 Pro Throughput (Verified Live)

From `runs/pretrain_smoke/twl10m_{adamw,muon}/pretrain_manifest.json` (`twl-10m`, **10,130,688 parameters**, `vocab=8192`, `batch=8`, `seq_len=128`, uncompiled PyTorch MPS fp32):

| Model & Optimizer | Device | Measured Throughput | 32K-Token Smoke Wall Time | Val Loss (`init` → `final`) |
| ----------------- | ------ | ------------------- | ------------------------- | --------------------------- |
| `twl-10m` (AdamW) | Apple M5 Pro MPS | **8,198 tok/s** | 4.00s | `9.0801` → `3.9945` |
| `twl-10m` (Muon)  | Apple M5 Pro MPS | **8,146 tok/s** | 4.02s | `9.0801` → `1.7603` |

## 3. Projected Training Time & Cost Table (Pending Capped CUDA Calibration)

> **Important Distinction:** Local M5 Pro numbers are **measured**; DigitalOcean CUDA numbers below are **conservative projections** until `scripts/do_pretrain_bootstrap.sh` (capped 2M-token, 15-min hard-timeout calibration) is authorized and executed on a real droplet.

| Run | Tokens | Local M5 Pro MPS (est. @ 8.2K–30K tok/s, `$0`) | DO RTX 4000 Ada (`$0.76/hr`, est. 120K tok/s `bf16`) | DO L40S (`$1.57/hr`, est. 250K tok/s `bf16`) | Storage Needed (Checkpoints + Shards) |
| --- | ------ | ---------------------------------------------- | ---------------------------------------------------- | -------------------------------------------- | ------------------------------------- |
| `twl-10m` @ 100M | 100M | ~55 min – 3.4 hr (**\$0**) | ~14 min (**~\$0.18**) | ~7 min (**~\$0.18**) | ~0.5 GB |
| `twl-10m` @ 500M | 500M | ~4.6 – 17 hr (**\$0**) | ~70 min (**~\$0.88**) | ~33 min (**~\$0.87**) | ~1.5 GB |
| `twl-30m` @ 1B   | 1B   | Not recommended locally | ~4.5 hr (**~\$3.40**) | ~2.2 hr (**~\$3.45**) | ~4 GB |
| `twl-125m` @ 2B  | 2B   | Not recommended locally | ~25+ hr (VRAM tight) | ~12–16 hr (**~\$19–\$25**) | ~12 GB |

## 4. Reproducible Deployment & Billing Safety
- **Bootstrap & Calibration Script:** `scripts/do_pretrain_bootstrap.sh` (enforces `timeout "${MAX_MINUTES}m"`, caps calibration at 2M tokens, logs `pretrain_manifest.json`).
- **Critical Billing Rule:** DigitalOcean GPU droplets **continue billing when powered off**. Always sync `runs/` back via `rsync`/`scp` and **destroy** the droplet immediately.
