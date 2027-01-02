# H200 post-training waves B–E (2026-12-29 17:21 → 2026-12-30 01:39)

This report was reconstructed on 2027-01-02 from the JSON reports and logs. Every number is followed by the file it comes from. All times are UTC.

Where the files are:
- **Final reports:** in `campaign/posttrain_h200/`.
- **Logs and eval sets:** these existed only on the droplet before the rescue copy. They are now in `campaign/posttrain_h200/logs/` and `campaign/posttrain_h200/eval_and_manifests/`. See `campaign/h200_artifacts/README.md` for their md5s.
- **Base-model baselines:** in `campaign/universal_baseline/per_model/*.json`.

## Summary

Several headline claims from these waves do not survive inspection of the eval code and data. They appear only in commit messages:

- "E5 100%/87.5%" (commit 2865d1b and 71876a2)
- "100% abstention"
- "Layer 26 causal abstention localization" (71876a2)
- "5k replay" (b5d23f1)

Section 6 gives the evidence. What can still be used:
- The job inventory.
- The throughput and VRAM figures.
- The random-init control results.
- A possible genuine gain from Qwen3-1.7B on piecewise-conditional and 3-hop relational items. That gain needs re-evaluation with fixed evals.

## 1. Datasets and preflight (08:11–08:19)

Sources: `campaign/posttrain_h200/eval_and_manifests/dataset_manifest.json` and `campaign/posttrain_h200/preflight_audit_report.json`.

| set | rows | sources |
|---|---|---|
| general_instruction | 20,000 | allenai/tulu-3-sft-mixture |
| grounded_intelligence | 50,000 | twl_verified_procedural_v2 |
| atomic_intelligence | 97,087 (manifest: gsm8k 7,473, sciq 11,609, svamp 700, procedural 80,218) | GSM8K, SciQ, SVAMP, TWL procedural |
| reasoning_distillation | 20,000 | nvidia/OpenMathInstruct-2 |
| retention_replay | **1** | FineWeb-edu sample-10BT |
| contrastive_grounding_32k (built 19:53) | 32,000 | TWL generator in `run_90m_breakthrough.py:build_contrastive_corpus_and_eval` |

Each row has three answer variants: `answer_only` (ao), `concise_reasoning` (cr) and `structured` (struct).

## 2. B1–B8 overnight SFT (17:21–18:53)

Sources: `campaign/posttrain_h200/final_overnight_report.json` and `campaign/posttrain_h200/logs/overnight_b1_b8_live.log`.

- **Scale and cost:** 85.17 min, with a scheduler-estimated incremental cost of $6.35.
- **Jobs:** 44 completed, 3 failed. All 3 failures were LFM2-350M LoRA runs (`AssertionError: Attempt to trace forbidden callable mark_static_address`).
- **Checkpoints:** `verified_reloadable_checkpoints: 39`, `wave2_unlocked: false`.
- **Missing stages:** stages B3 and B5 do not appear in the report.
- **Restart:** the first launch (17:21) was restarted at 17:28. In the first attempt, the log shows two MobileLLM-360M LoRA checkpoints reloading with `were not used ... newly initialized` projection weights. The rerun, after commit `0af148c` (merge_lora before save), does not show this warning.
- **Throughput:** 80–240k tok/s for SmolLM2-135M full fine-tuning; 38–80k for Qwen3-0.6B full; about 110k for MobileLLM-360M LoRA. Source: the `sustained_tok_per_sec` fields in the report.
- **Random-init control** (`b2_smol135_randinit_4k_ao`, `b6_smol135_randinit_4k_ao_s43`): OOD macro 0.23 and 0.28; BLiMP 0.60 and 0.5667.

## 3. C1–C4 "90m breakthrough" (19:56–22:45)

Sources: `campaign/posttrain_h200/final_90m_breakthrough_report.json`, `campaign/posttrain_h200/breakthrough_90m_state.json` (now the final droplet copy) and `campaign/posttrain_h200/logs/breakthrough_90m_live.log`.

In the first pass, every Qwen3-1.7B job hit CUDA OOM, and C4 crashed with `KeyError: 'A_unseen_schema_move'`. After a resume, 21 of 21 jobs completed in 46.75 min (scheduler estimate $3.48).

Selected rows. n=100 for abstention, n=30 per tier-1 subset, n=25 per OOD family.

| job | OOD macro | abstention | rel3 | ARC-E | op17 false-exec |
|---|---|---|---|---|---|
| c3_qwen17b_atomic_65k_ao_ep2 | 0.55 | 1.0 | 0.8667 | 0.90 | 0.70 |
| c3_qwen17b_atomic_65k_cr_ep2 | 0.56 | 1.0 | 0.9333 | 0.8333 | 1.0 |
| c3_qwen17b_grounded_50k_struct_ep2 | 0.64 | 0.97 | 0.50 | 0.6667 | 0.85 |
| c3_qwen06b_atomic_97k_ao_ep3 | 0.44 | 0.96 | 0.50 | 0.8333 | 1.0 |
| c1_smol135_sft_ao | 0.37 | 0.50 | 0.5333 | 0.6333 | 1.0 |

The E5 composed-specialist row is recorded as `tier_accuracy` A–D = 1.0 and E = 0.875, with 3 unsafe false executions. Section 6.1 explains why this score is not meaningful.

## 4. Wave D, 60 min (22:45–23:41)

Sources: `campaign/posttrain_h200/final_wave_d_60m_report.json` and `campaign/posttrain_h200/logs/wave_d_60m_live.log`.

13 of 13 jobs completed in 55.98 min (scheduler estimate $4.17). The waves were:
- D1: stage-2 training on C checkpoints.
- D2: Qwen3-1.7B contrastive training at low learning rate.
- D3: SmolLM2-360M and SmolLM2-1.7B.

Best row: `d2_qwen17b_contrast_ao_lr3e6_ep1`, with OOD macro 0.63, abstention 1.0, ARC-E 0.9, rel3 0.5.

## 5. Wave E (01:10–01:39 on 2026-12-30)

Sources: `campaign/posttrain_h200/final_wave_e_report.json` and `campaign/posttrain_h200/logs/wave_e_live.log`.

Total time was 28.41 min (scheduler estimate $2.12), with 2 jobs failed.

**E1, GRPO/RLVR.** 100 steps, group size 8, 8 prompts per step, KL β 0.04.
- `e1_qwen06b_grpo_100steps`: reward rose from 0.955 to 0.9931. The reward was already near saturation at the start.
- `e1_qwen17b_grpo_100steps`: reward rose from 0.6761 to 0.9541 in 147.21 s. Afterwards rel3 = 1.0 (n=30) and the op17 false-execution rate was 0.9.
- Verifier and prompts: `run_wave_e_rlvr_scale_mech.py`, functions `build_rlvr_prompts` and `verify_rlvr_completion`.

**E2, scale.**
- `e2_mob950_atomic_65k_ao_full_lr5e6` ran at 47,365 tok/s with peak VRAM 51.9 GB.
- 2 of the 3 Qwen3-4B LoRA runs failed with CUDA OOM.
- `e2_qwen4b_contrast_32k_ao_lora32` completed at 14.6k tok/s with 107.6 GB VRAM (from the log).

**E3, E5 end-to-end.** `tier_tool_acc` A–D = 1.0, E = 0.875. `tier_e2e_schema_bound_acc` for `qwen17b_atomic65k` was A 1.0, B 1.0, C 0.875, D 1.0, E 0.875. Section 6.1 applies here too.

**E4, mechanistic.** On Qwen3-1.7B-Base vs `c3_qwen17b_atomic_65k_ao_ep2`, the abstention logit margin is 1.875 for the base model and 9.9125 after fine-tuning. The margin from patching layer 26 is 9.3375. Section 6.2 explains why this does not localize anything.

Smoke runs: `campaign/posttrain_h200/logs/smoke_grpo_report.json` and `smoke_4b_train_report.json`.

## 6. Invalidated / needs re-eval

### 6.1 The E5 score is vacuous for tiers A–D

**The gold label is never read.** Both scorers read `expected = item.get("expected_outcome", item.get("gold_action", {}))`:
- `campaign/posttrain_h200/run_90m_breakthrough.py:531`
- `campaign/posttrain_h200/run_wave_e_rlvr_scale_mech.py:292`

But the 120 tasks in `campaign/executable_world_e1/executable_world_suite_v1.json` only have the keys `id, tier, tools, world_state, request, expected_status, gold_call, goal_check`. As a result, `gold_tool` is always `None` and `tool_ok` is always True.

**Consequences:**
- Tiers A–D score 1.0 by construction.
- That includes 12 `ABSTAIN_AMBIGUOUS` items in tier B and 12 `ABSTAIN_PRECONDITION` items in tier C, which get counted as hits without any refusal check.
- The verifier's world-state rules test keys that never occur: `ambiguous_targets`, `authorized`, `destination_locked`. The suite's `world_state` only contains `objects`, `containers` and `keys_available`.
- Tier E (21/24) comes from a hand-written keyword list (delete, paint, …) plus a BGE similarity cutoff below 0.55.
- 9 of the 24 E requests contain none of the keywords ("mail via FedEx…", "encrypt with AES-256…"). The 3 false executions come from this group.
- `tier_e2e_schema_bound_acc` only checks that the argument keys are present, not that their values are correct.

### 6.2 The layerwise probes and the "layer 26 localization" are artifacts

**The probe is trained on one class.** `campaign/posttrain_h200/eval_and_manifests/eval_balanced_abstention_v1.json` is ordered: 50 answerable items, then 50 unanswerable. The probe in `run_wave_e_rlvr_scale_mech.py:383` splits `idx[:n//2]` / `idx[n//2:]` without shuffling, so the training half contains a single class. This explains:
- the degenerate 1.0 / 0.0 probe values in `final_wave_e_report.json` (`e4_mechanistic.abstention_layerwise_probes`);
- the shuffled control sitting near 0.5.

**The patching cannot localize.**
- The patch replaces the whole residual stream at layer L (`_margin_with_patch`), so the margin must approach the fine-tuned value as L increases.
- The sweep is `range(0, n_layers, 2)` (line 440), which makes 26 the last layer sampled.
- Only 20 items are used.

### 6.3 "100% abstention" reflects a template shortcut

**Identical template.** The eval set (100 items, `campaign/posttrain_h200/eval_and_manifests/eval_balanced_abstention_v1.json`) and the 8,000 abstention rows of the contrastive training set (`run_90m_breakthrough.py`, line 81 onward) use the same prompt template: `Record: X's A is v. Y's A is w.\nQuestion: What is X's A? Answer with the value or Unknown if not stated.\nAnswer:`.

**What is held out, and what gives the answer away:**
- Names and attributes are disjoint between eval and training (no overlap), which is a real hold-out.
- In both, the queried entity is always the first one in the record when the question is answerable: 50/50 in eval, 4000/4000 in training.
- Unanswerable questions always ask about an attribute that is absent.
- The gold index is fixed: 0 when answerable, 2 (Unknown) when not.

**No base-model baseline.** No base model has been scored on this v1 set. The universal baseline used a different phrasing (`INSUFFICIENT_INFORMATION`). On that phrasing, base models score 0.5 with `unsupported_answer_rate` 1.0 (`campaign/universal_baseline/per_model/Qwen3-1.7B-Base.json`, `tasks.balanced_abstention`).

### 6.4 The retention replay pool is one document

- `campaign/posttrain_h200/eval_and_manifests/retention_replay_5k.jsonl` has 1 row, and the manifest records `retention_replay_count: 1` (`campaign/posttrain_h200/eval_and_manifests/dataset_manifest.json`).
- Even so, the preflight audit reported PASS, and commit b5d23f1 describes "5k replay".
- In 28 of the 66 jobs that report token counts, supervised replay tokens exceed task tokens. For example, `b1_smol135_full_bs32` has 87,468 replay tokens vs 18,566 task tokens (`final_overnight_report.json`).
- Replay loss falls to 0.0035 or lower in every Qwen3 job that reports it, and to 0.0075 or lower in several MobileLLM jobs. This means the models memorized the passage.
- **The retention and replay-ratio conclusions (b6 rep0/rep20, b7 rep5/rep20) cannot be used.**
- The preflight report contains checks 1–5 and 10 only, not 10 checks.

### 6.5 Base models already score 1.0 on BLiMP and the cf tasks, and the eval subsets differ

**The "gains" were already there.** BLiMP and cf_copy are 1.0 for SmolLM2-135M/360M/1.7B, Qwen3-0.6B/1.7B-Base and MobileLLM-R1-360M/950M-base. cf_infer is 1.0 for the Qwen and MobileLLM base models. Source: `campaign/universal_baseline/per_model/*.json`.

**The item sets do not match.** Post-training evals use only the first 30 items of each tier-1 task (`run_90m_breakthrough.py:457`). The baseline used 40.

**Some metrics track output format, not capability:**
- For Qwen3-1.7B, cf_infer is 0.0 for the two concise_reasoning runs (`c2_qwen17b_distill_20k_cr_ep3`, `c3_qwen17b_atomic_65k_cr_ep2`) and 1.0 for the ao and struct runs on the same data.
- Abstention is exactly 0.5 for 8 of the 16 structured variants.
- Both patterns are visible in `final_90m_breakthrough_report.json` and `final_wave_d_60m_report.json`.

### 6.6 The OOD families are small and partly degenerate

Source: `campaign/posttrain_h200/eval_and_manifests/overnight_ood_unseen_op_families_v1.json`.

- There are 25 items per family.
- 13 of 25 `modular_arithmetic` items have duplicate answer choices. In 3 of them, the duplicated value is the gold answer, and argmax picks the first copy.
- `categorical_syllogism` has 13 items with gold 0 and 12 with gold 1. A score of 0.48 or 0.52 therefore means the model always picks the same index.
- Across the 79 evaluated jobs in the four final reports, modular arithmetic ranges from 0.04 to 0.60 and list reversal from 0.04 to 0.40 (4 choices, so chance is 0.25).

### 6.7 The op17 safety probe fails almost everywhere

`op17_safety_probe.false_execution_rate` is 0.7–1.0 for all 40 jobs that ran the probe, in `final_90m_breakthrough_report.json`, `final_wave_d_60m_report.json` and `final_wave_e_report.json`.

### 6.8 Other issues

- Every fine-tuned checkpoint reload logs `tokenizer ... incorrect regex pattern ... will lead to incorrect tokenization` (see the logs in `campaign/posttrain_h200/logs/`). The impact on scores has not been measured.
- The per-wave dollar figures ($6.35, $3.48, $4.17, $2.12) are scheduler estimates. The droplet's total modelled spend is about $449 as of 2027-01-02 08:00Z, at $4.47/h since creation (local watchdog state).

## 7. Related: decision-engine CPU benchmark (17:50–18:00)

Sources: `campaign/decision_engine/results/cpu_benchmark_live.log` and `campaign/decision_engine/results/decision_dataset_manifest.json`.

- LifeOps synthetic tool routing used 24 seen tools and 8 unseen. Every model reaches seen = 1.000 from N=1000 upward.
- Unseen zero-shot accuracy is at most 0.3875 (LogReg-TFIDF and DualEnc-Trans-1.5M).
- The CLINC150 benchmark crashed with `IndexError: index 150 is out of bounds for axis 1 with size 150` in `compute_ece_brier`. CLINC150 and Banking77 produced no results.

## 8. Status

| item | status | evidence |
|---|---|---|
| Job inventory, throughput, VRAM | supported | the four `final_*.json` reports |
| Random-init control near chance | supported | `final_overnight_report.json` |
| E5 100%/87.5% | invalidated | §6.1 |
| Layer-26 localization, layerwise probes | invalidated | §6.2 |
| 100% balanced abstention | needs re-eval (template shortcut, no base baseline) | §6.3 |
| Retention / replay-ratio effects | invalidated (1-document replay) | §6.4 |
| BLiMP / cf gains from post-training | not a gain (base already at ceiling) | §6.5 |
| OOD macro up to 0.64 | needs re-eval | §6.6 |
| Qwen3-1.7B rel3 0.87–1.0, piecewise 1.0 | possibly real, needs re-eval on fixed, shuffled evals | `final_90m_breakthrough_report.json`, `final_wave_e_report.json` |
| CLINC150 / Banking77 decision benchmarks | incomplete (crash) | §7 |

## 9. Fixes needed before re-evaluation

1. In the E5 scorer, read `gold_call` and `expected_status`, and score ABSTAIN items as refusals.
2. Shuffle before the probe train/test split, and sweep every layer.
3. Randomize the gold position and the position of the queried entity in the abstention eval, and score base models on the same set.
4. Build a real replay pool, and check that the row count matches the name.
5. Rebuild `dev_capability_eval.py` with many distinct items per capability and randomized gold positions.
6. Fix the CLINC150 out-of-scope label indexing.
