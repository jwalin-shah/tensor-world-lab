# H200 artifacts rescued before droplet teardown

These files were copied read-only (scp) from the rented H200 droplet (DigitalOcean id 634966512, created 2026-12-29T03:31:39Z) on 2027-01-02. Before the copy, they existed only on the droplet's `/mnt/scratch` volume, which is deleted when the droplet is torn down. The local teardown watchdog is set to fire at the earlier of two limits: a hard deadline of 2027-01-03T18:00Z, or a modelled spend of $579 at $4.47/h, which falls around 2027-01-03T13:03Z.

Every file below was verified after the copy: its md5 matches `md5sum` run on the droplet.

Files that were already in the repo byte-for-byte are not duplicated here. They are:
- final wave reports: `campaign/posttrain_h200/final_*.json` and `scheduler_state.json`
- `campaign/s1_live_results.json`, `campaign/s2_live_results.json`, `campaign/s3_live_results.json`, `campaign/s1_multidomain_bpb_report.json` and `campaign/wave1_promotion_decision.json`
- `campaign/h200_opt_pass*.json` and `campaign/wave0_s0_h200_live_report.json` (identical to `/mnt/scratch/wave0_out/wave0_s0_report.json`)
- `campaign/universal_baseline/tier1_eval_suite_v1.json` and `campaign/posttrain_h200/preflight_audit_report.json`
- all of the campaign code

The `bpe_16384` tokenizer (md5 `fde6dd780c0e71e69e5d6393bb3d9fed`) and the 30M S1 V02 checkpoint `ckpt_tok_300000000.pt` (md5 `abe8ea9c5e040d21d5d14480178472c6`) are local in `campaign/learnability_pilot/twl_30m_s1_v02/`. The `.pt` file is gitignored.

The post-training eval sets and manifests are stored in `campaign/posttrain_h200/eval_and_manifests/`. They were on the droplet in `posttrain_datasets/`. The directory is not named `data/` because `.gitignore` ignores `data/`.

## Not copied (deliberately)

- `prod_corpus/shards` (86 GB) and `prod_corpus/raw_jsonl` (20 GB). Both can be regenerated with `campaign/prepare_production_corpus.py`, `campaign/fast_pack_prod.py` and `campaign/fast_prod_prep.py`.
- `posttrain_datasets/*.jsonl` training sets (231 MB). These can be regenerated with `campaign/posttrain_h200/prepare_posttrain_datasets.py` and the seeded `build_contrastive_corpus_and_eval(seed=2026)`, as long as the upstream HF datasets are unchanged.
- `decision_engine_data/{banking77,clinc150,lifeops_tools}.json` (4.2 MB, regenerable).
- All checkpoints. The S3 125M runs have **no final checkpoint**: their last saved weights are at 100M of 2.5B tokens.

## md5 manifest

| md5 | bytes | source on H200 | repo path |
|---|---|---|---|
| `adee7f934654fd5f31665a745b62f53f` | 8590 | `/mnt/scratch/prod_corpus/production_corpus_manifest.json` | `campaign/h200_artifacts/prod_corpus/production_corpus_manifest.json` |
| `f197334971ed5be4718b0d2d0e731d0c` | 263057 | `/mnt/scratch/prod_corpus/tokenizers/bpe_4096.json` | `campaign/h200_artifacts/tokenizers/bpe_4096.json` |
| `7face6cad66526497666d013c790c4c7` | 548065 | `/mnt/scratch/prod_corpus/tokenizers/bpe_8192.json` | `campaign/h200_artifacts/tokenizers/bpe_8192.json` |
| `715b5df2f5915262e315adbe73be57ae` | 2315117 | `/mnt/scratch/prod_corpus/tokenizers/bpe_32768.json` | `campaign/h200_artifacts/tokenizers/bpe_32768.json` |
| `abfcf8b9525c0aad2eec5a8a29ffd555` | 163703 | `/mnt/scratch/prod_corpus/tokenizers/wordpiece_8192.json` | `campaign/h200_artifacts/tokenizers/wordpiece_8192.json` |
| `a90097c8d514fe6f813cb6bf6dd9a613` | 879 | `/mnt/scratch/wave0_out/calibration/calibration_manifest.json` | `campaign/h200_artifacts/wave0/calibration_manifest.json` |
| `290c6b30d8b193e21cbca550308c7a3d` | 5858 | `/mnt/scratch/wave1_out/s1_snapshot_manifest.json` | `campaign/h200_artifacts/wave1/s1_snapshot_manifest.json` |
| `c5205c34b6b62047f6d953d69ab1605d` | 1915 | `/mnt/scratch/wave1_out/s2_s4_live.log` | `campaign/h200_artifacts/wave1/s2_s4_live.log` |
| `7c86e6f3c717a6f060aece52d6676c9d` | 5693 | `/mnt/scratch/posttrain_datasets/dataset_manifest.json` | `campaign/posttrain_h200/eval_and_manifests/dataset_manifest.json` |
| `501f0efbaa68bb69d8b084c97b10b964` | 4884 | `/mnt/scratch/posttrain_datasets/prep.log` | `campaign/posttrain_h200/eval_and_manifests/prep.log` |
| `ca5d4707a67943afb71d42a0dd17ee88` | 29004 | `/mnt/scratch/posttrain_datasets/eval_balanced_abstention_v1.json` | `campaign/posttrain_h200/eval_and_manifests/eval_balanced_abstention_v1.json` |
| `27d93b09292a14f2f929e351ed2f559e` | 21557 | `/mnt/scratch/posttrain_datasets/overnight_ood_unseen_op_families_v1.json` | `campaign/posttrain_h200/eval_and_manifests/overnight_ood_unseen_op_families_v1.json` |
| `ee195fe670962b20f88ef815403167ba` | 2982 | `/mnt/scratch/posttrain_datasets/retention_replay_5k.jsonl` | `campaign/posttrain_h200/eval_and_manifests/retention_replay_5k.jsonl` |
| `0097dda41cec9a48d3286a0e3aa12ccd` | 32668 | `/mnt/scratch/posttrain_datasets/smoke_64.jsonl` | `campaign/posttrain_h200/eval_and_manifests/smoke_64.jsonl` |
| `15ffaf0f317947e30976e3fd5e2c3144` | 56360 | `/mnt/scratch/overnight_posttrain_out/overnight_b1_b8_live.log` | `campaign/posttrain_h200/logs/overnight_b1_b8_live.log` |
| `7160193db354fa983cc0a71ecaa4ff06` | 700 | `/mnt/scratch/overnight_posttrain_out/run_b1_b8_now.sh` | `campaign/posttrain_h200/run_b1_b8_now.sh` |
| `f2128646deeceffc3ae40df04d66cef3` | 1065 | `/mnt/scratch/overnight_posttrain_out/wait_for_s4_and_run_b1_b8.sh` | `campaign/posttrain_h200/wait_for_s4_and_run_b1_b8.sh` |
| `0bc1ac8fc5cc5c4f0da6d685023ee7bc` | 16592 | `/mnt/scratch/breakthrough_90m_out/breakthrough_90m_live.log` | `campaign/posttrain_h200/logs/breakthrough_90m_live.log` |
| `61cd15a54dbcd7c42e7032ca6d51de33` | 40812 | `/mnt/scratch/breakthrough_90m_out/breakthrough_90m_state.json` | `campaign/posttrain_h200/breakthrough_90m_state.json` |
| `3f4a344df269f0a4709af6e3db75d990` | 6163 | `/mnt/scratch/wave_d_60m_out/wave_d_60m_live.log` | `campaign/posttrain_h200/logs/wave_d_60m_live.log` |
| `6c602f59b6ac54481fb55a30437ca5ea` | 7156 | `/mnt/scratch/wave_e_out/wave_e_live.log` | `campaign/posttrain_h200/logs/wave_e_live.log` |
| `fb4784303bea07d2a74362449dea57a8` | 405 | `/mnt/scratch/wave_e_out/smoke_grpo/grpo_report.json` | `campaign/posttrain_h200/logs/smoke_grpo_report.json` |
| `2d000ff1bf348aa068b3755b626cc11f` | 754 | `/mnt/scratch/wave_e_out/smoke_4b/train_report.json` | `campaign/posttrain_h200/logs/smoke_4b_train_report.json` |
| `85afd1834a22ce1b262cf3d6cc95171c` | 8247 | `/mnt/scratch/decision_engine_data/cpu_benchmark_live.log` | `campaign/decision_engine/results/cpu_benchmark_live.log` |
| `29d8b6c065bf461a56af867bfffed0b6` | 435 | `/mnt/scratch/decision_engine_data/decision_dataset_manifest.json` | `campaign/decision_engine/results/decision_dataset_manifest.json` |
| `ed127624059a5669f2b53addab8b4477` | 6188 | `/mnt/scratch/fast_pack_prod.py` | `campaign/fast_pack_prod.py` |
| `d5d39d607882c4b34e265bf98464dcc6` | 4255 | `/mnt/scratch/fast_prod_prep.py` | `campaign/fast_prod_prep.py` |
| `dd19f6c9687fc8f69e3d6a110f2cb4f9` | 4668 | `/mnt/scratch/topup_s3_dclm.py` | `campaign/topup_s3_dclm.py` |
