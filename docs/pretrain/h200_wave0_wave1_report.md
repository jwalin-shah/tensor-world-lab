# H200 Wave 0 and Wave 1: from-scratch pretraining (2026-12-29)

This report was reconstructed on 2027-01-02 from the JSON reports and logs on the H200 droplet (id 634966512) and in this repo. Every number is followed by the file it comes from.

- `campaign/...` paths are in this repo.
- `/mnt/scratch/...` paths were on the droplet. Small ones are now copied under `campaign/h200_artifacts/` (see its README for md5s).
- All times are UTC. The git commit times are PST.

## Summary

- **BPE-16k is the best tokenizer at 30M.** It wins on dev bits-per-byte (bpb) and on 6 of 8 domains. It also beats an untied 8k control that has the same total parameters.
- **WordPiece-8k and Muon both do worse** at equal tokens.
- **The 70% FineWeb-edu / 30% DCLM mixture has the lowest dev-edu bpb**, at 30M (500M tokens) and at 125M (2.5B tokens, 1.2052 bpb).
- **The most reliable throughput figure** is 436k tok/s sustained end-to-end for the 125M model over about 95 minutes.
- **The S4 promotion decision (`promote=False`) is not trustworthy.** It depends on a capability suite whose "factual" task has only 4 distinct items (§5).
- **No final 125M S3 weights exist.** The last checkpoint is at 100M of 2.5B tokens.

## 1. Wave 0: calibration and throughput (03:39–04:04)

Data-prep calibration (`campaign/h200_artifacts/wave0/calibration_manifest.json`):
- download and decode: 0.9 MB/s
- dedup: 916.4 docs/s
- tokenize: 0.608 Mtok/s
- bytes per token: 3.347 at 4k, 3.771 at 8k, 4.152 at 16k, 4.461 at 32k

Throughput matrix (`campaign/wave0_s0_h200_live_report.json`, `gpu_throughput_matrix`). Each measurement window is 0.2–1.5 s (122k–983k tokens), so these are microbenchmarks, not sustained rates.

| scale | ctx | V | mode | tok/s | MFU % |
|---|---|---|---|---|---|
| 10M | 1024 | 8192 | 2×MPS | 3,012,867 | 13.49 |
| 30M | 1024 | 8192 | single | 1,235,771 | 22.12 |
| 30M | 1024 | 8192 | 2×MPS | 1,372,618 | 24.57 |
| 50M | 1024 | 16384 | 2×MPS | 900,469 | 22.56 |
| 125M | 1024 | 16384 | single | 386,638 | 23.62 |
| 125M | 1024 | 16384 | 2×MPS | 447,913 | 27.36 |

Optimization pass, 125M at ctx 1024 (`campaign/h200_opt_pass_report.json`):

| config | tok/s | full MFU % |
|---|---|---|
| ref, bs8 | 412,323 | 31.48 |
| native GQA, bs32 (best) | 495,096 | 37.8 |
| Liger FLCE, bs32 | 482,480 | 36.84 |
| Liger full, bs32 | 411,191 | 31.4 |
| CUDA graphs, bs32 | 263,780 | 20.14 |
| Muon, bs32 | 235,473 | 17.98 |
| FP8, bs32 | 125,561 | 9.59 |

In the same file, progressive context (256→512→1024) reached val loss 7.3041 vs 7.3676 at fixed context, but ran at 537k vs 644k tok/s.

Profile pass (`campaign/h200_opt_pass2_profile.json`):
- Vectorized bmm with K=8 models: 2,039,669 tok/s aggregate.
- Pure bf16 parameters: 532,463 tok/s vs 492,014 with an fp32 master copy.
- Async checkpoint stall: 0.264 s vs 0.356 s for a synchronous save.

## 2. Production corpus (04:51–05:52)

Source: `campaign/h200_artifacts/prod_corpus/production_corpus_manifest.json`.

- Build time: 3550.5 s.
- 7 separate sources: dclm_baseline, dclm_qc7_fw3_exact, fineweb_edu, cosmopedia_v2, finemath_4plus, python_edu, tinystories.
- Tokenizers: BPE at 4096, 8192, 16384 and 32768, plus WordPiece-8192 (actual vocab 8303). The tokenizer JSONs are in `campaign/h200_artifacts/tokenizers/`, except 16k, which is in `campaign/learnability_pilot/twl_30m_s1_v02/bpe_16384.json`.
- Unique tokens per source under BPE-16k: dclm_baseline 1,224,370,792; dclm_qc7_fw3_exact 2,857,532,093; fineweb_edu 1,971,463,326; cosmopedia_v2 302,817,784; finemath_4plus 439,742,331; python_edu 481,905,553; tinystories 406,768,040.
- Dev set: 40,368,784 raw UTF-8 bytes.
- Supporting scripts that previously existed only on the droplet: `campaign/fast_pack_prod.py`, `campaign/fast_prod_prep.py`, and `campaign/topup_s3_dclm.py` (the CPU top-up that meets S3's unique-token floors).

## 3. Wave 1 S1: architecture, tokenizer and optimizer screen (04:33–06:21)

Sources: `campaign/s1_live_results.json` and `campaign/s1_multidomain_bpb_report.json`.

- **Base setup:** 30M non-embedding parameters (L10, d512, H8, KV4), tied embeddings, AdamW with WSD schedule, ctx 1024, 300M tokens, **one seed per arm**.
- **Mixture:** DCLM 0.40 / FineWeb-edu 0.35 / Cosmopedia 0.10 / FineMath 0.075 / Python 0.075. FineWeb-edu was snapshotted to 200M unique tokens (`campaign/h200_artifacts/wave1/s1_snapshot_manifest.json`).
- **Multi-domain bpb** uses 16,384 scored tokens per domain. X02 and X03 are absent from that report. "6-dom mean" below averages fineweb_edu, dclm, cosmopedia, finemath, python_edu and tinystories.

| run | change | total params | dev-edu bpb | 6-dom mean bpb | tok/s |
|---|---|---|---|---|---|
| CTRL | V8k BPE | 33,696,256 | 1.4001 | 1.2081 | 1,065,717 |
| V01 | V4k | 31,599,104 | 1.3875 | 1.2242 | 1,105,047 |
| V02 | V16k | 37,890,560 | 1.3793 | 1.1772 | 1,005,635 |
| V03 | WordPiece 8k | 33,753,088 | 1.4117 | 1.3244 | 1,047,742 |
| V04 | untied 8k | 37,890,560 | 1.3946 | 1.2073 | 1,084,746 |
| A01 | L18/d384 | 34,125,696 | 1.3953 | 1.2042 | 814,722 |
| A02 | L6/d640 | 34,005,120 | 1.4102 | 1.2186 | 1,282,060 |
| A03 | MHA | 33,860,096 | 1.3926 | 1.2068 | 1,098,594 |
| O01 | Muon (2D) + AdamW | 33,696,256 | 1.4815 | 1.3131 | 675,640 |
| O02 | cosine LR | 33,696,256 | 1.4215 | 1.2379 | 1,138,082 |
| X01 | 125M, L16/d768, V16k, 250M tok | 113,271,552 | 1.3552 | 1.1508 | 251,585 |
| X02 | 125M, L30/d576 | 112,322,880 | 1.3540 | n/a | 184,510 |
| X03 | 125M, V32k | 125,854,464 | 1.3437 | n/a | 238,834 |

The S1 125M runs report 185–252k tok/s, while S3 sustained 436k tok/s. The result JSON does not record concurrency, so the gap is unexplained.

## 4. Wave 1 S2: data-mixture screen (06:2x–07:37)

Source: `campaign/s2_live_results.json`, also in the log `campaign/h200_artifacts/wave1/s2_s4_live.log`.

Setup: 30M, V02 config (BPE-16k), 500M tokens, about 1.09M tok/s sustained.

| mixture | seed | dev-edu bpb | capability macro acc |
|---|---|---|---|
| M_fineweb_edu_heavy_70_30 (FW-edu 0.7 / DCLM 0.3) | 42 | 1.3486 | 0.6714 |
| M_edu_base_v1 (S1 mix) | 42 / 43 | 1.3530 / 1.3522 | 0.6679 / 0.6286 |
| M_datadecide_dclm_qc7_fw3_exact | 42 / 43 | 1.3987 / 1.4044 | 0.4571 / 0.4679 |
| M_dclm_qc7_fw3_plus_math_code | 42 | 1.4087 | 0.6893 |
| M_smollm2_135m_adapted | 42 / 43 | 1.4525 / 1.4513 | 0.6214 / 0.5571 |
| M_tinystories_negative_ctrl | 42 | 2.5932 | 0.4357 |

Across seeds, bpb moves by 0.0008–0.0057, but capability moves by up to 0.0643 (smollm2_adapted). The dev bpb set is FineWeb-edu text, so the edu-heavy win is partly in-domain by construction.

## 5. Wave 1 S3 (07:37–10:49) and the S4 gate

Sources: `campaign/s3_live_results.json` and `campaign/wave1_promotion_decision.json`.

**Architecture.** The code uses the X03 spec: `s3_spec = s1_125m_winner["spec"]` in `campaign/wave1_s1_s4_runner.py`. That gives 125,854,464 total parameters (100,688,640 non-embedding), L16/d768, **BPE-32k, tied**. The field `s1_propagated_config.tok: bpe_16384` in the decision file describes the 30M winner, not S3.

| role | mixture | tokens | dev-edu bpb | cap macro acc | sustained tok/s | elapsed s |
|---|---|---|---|---|---|---|
| winner | M_fineweb_edu_heavy_70_30 | 2,500,001,792 | 1.2052 | 0.6429 | 436,384 | 5728.9 |
| control | M_smollm2_135m_adapted | 2,500,001,792 | 1.2715 | 0.6714 | 438,612 | 5699.8 |

**S4 gate result** (`wave1_promotion_decision.json`): `s4_promote_to_wave2: false`, with reason `bpb_ok=True (1.2052 vs ctrl 1.2715), cap_ok=False (0.6429 vs ctrl 0.6714)`.

**Missing final weights.** The `saved_checkpoints` list in `campaign/s3_live_results.json` stops at `ckpt_tok_100000000.pt`. On the droplet, `/mnt/scratch/wave1_out/s3/{winner,control}/` contained only checkpoints at 0, 1M, 5M, 10M, 25M, 50M and 100M tokens. The 2.5B-token models cannot be recovered.

## 6. Caveats: the capability suite does not support fine-grained conclusions

Source code: `campaign/dev_capability_eval.py`, `build_dev_capability_suite`.

- **Gold is always index 0**, for all 7 capabilities.
- **`factual_knowledge`** is 4 distinct facts, each repeated 50 times.
- **`linguistic_competence`** is 8 nouns in 2 templates.
- **`fail_closed_abstention`** is one template whose answer is always the literal string `" INSUFFICIENT_INFORMATION"`.
- The reported Wilson CIs at n=200 therefore overstate precision a great deal.

These limits explain the patterns in `campaign/wave1_promotion_decision.json`:
- linguistic and abstention at 1.0 everywhere;
- `compositional_gen` at 0.0, below the 0.333 chance rate (a systematic preference for one distractor);
- `relational_reasoning` at exactly 0.5 with margin ≈ 0.

**The S4 gate hinged on one fact.** The macro difference between the two S3 runs is −0.0285. Most of it comes from `factual_knowledge`: 0.75 (150/200) for the winner vs 1.0 for the control, which is 3 of 4 facts vs 4 of 4. The S1 and S2 "best capability" Pareto labels are within the observed seed noise.

## 7. Status

| item | status | evidence |
|---|---|---|
| BPE-16k > 8k/4k/WordPiece at 30M | supported, single seed | `campaign/s1_live_results.json`, `campaign/s1_multidomain_bpb_report.json` |
| Muon worse than AdamW at equal tokens (30M) | supported, single seed | `campaign/s1_live_results.json` |
| FW-edu 70/30 lowest dev-edu bpb | supported, with in-domain caveat | `campaign/s2_live_results.json`, `campaign/s3_live_results.json` |
| H200 throughput (436k tok/s sustained at 125M) | supported | `campaign/s3_live_results.json` |
| S4 capability gate / promote=False | invalidated, needs re-eval | `campaign/dev_capability_eval.py`, `campaign/wave1_promotion_decision.json` |
| Final S3 125M weights | lost, never saved | `campaign/s3_live_results.json` (`saved_checkpoints`) |
