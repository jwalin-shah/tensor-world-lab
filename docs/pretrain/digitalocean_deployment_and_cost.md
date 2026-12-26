# Section 7: DigitalOcean Readiness, Deployment & Measured Cost Estimate

> **Authorization Boundary:** Zero DigitalOcean droplets have been provisioned, zero credits have been spent, and no paid workloads have been launched. Any GPU launch requires explicit HomeBase/Bridge authorization.

## 1. Local Infrastructure & Credit Audit Status
- **`doctl` CLI:** **Not installed locally** (`which doctl` returned not found).
- **Environment variables:** No `DIGITALOCEAN_ACCESS_TOKEN` set in shell environment.
- **Action Required Before Cloud Launch:**
  1. Verify DigitalOcean credit balance, expiration date, and GPU droplet eligibility in the DO Billing console (or install `brew install doctl && doctl auth init && doctl balance get`).
  2. Verify regional availability for RTX 4000 Ada (`$0.76/hr`) or L40S (`$1.57/hr`).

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
