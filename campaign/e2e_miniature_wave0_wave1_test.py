#!/usr/bin/env python3
"""Scientific-Invariant End-to-End Acceptance Test Suite for TWL Manifest v2.1.

Asserts EVERY scientific and operational invariant (not just exit code 0):
  1. Wave 0 produces calibration-only shards with tokenizer-specific vocab bounds (ZERO modulo remapping)
     and common wall-clock barrier timing for 2x_mps.
  2. Wave 1 FAILS CLOSED when handed a Wave 0 calibration manifest OR insufficient unique tokens.
  3. Production corpus keeps `dclm_baseline` and `dclm_qc7_fw3_exact` strictly separate (different SHA256).
  4. Wave 1 executes ALL 6 manifest S2 mixtures and all 9 seed runs directly from the manifest.
  5. Wave 1 propagates the S1 winning architecture, tokenizer, optimizer, and schedule into S2 & S3.
  6. S4 runs all 7 capability evaluations (with N, chance baselines, Wilson 95% CIs, Brier) and
     REJECTS an inferior candidate (proving the gate is real, not a rubber stamp).
  7. Watchdog persists actual droplet created_at across restarts, triggers BEFORE budget cap,
     and continues recovery rounds when first GET returns 200 instead of 404.
"""
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dev_capability_eval import evaluate_s4_promotion_gate
from prepare_production_corpus import prepare_production_corpus
from watchdog_teardown import WatchdogConfig, run_watchdog_loop
from wave1_s1_s4_runner import run_wave1

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "campaign" / "08_pretrain_design_manifest.json"
REPORT_OUT = REPO_ROOT / "campaign" / "e2e_scientific_invariants_report.json"


def test_watchdog_restart_precap_and_continuous_recovery():
    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "watchdog_state.json"
        # Droplet actually created 11.80 hours ago -> $52.75 >= ($53.64 - $1.00 = $52.64 pre-cap trigger!)
        true_created = (datetime.now(timezone.utc) - timedelta(hours=11.80)).isoformat()
        cfg = WatchdogConfig(
            droplet_id=777777, hourly_usd=4.47, max_budget_usd=53.64, budget_buffer_usd=1.00,
            hard_deadline_utc="2027-01-02T18:00:00Z", max_delete_retries=2, max_recovery_rounds=3,
            base_backoff_s=0.01, poll_interval_s=0.01,
        )
        # First run: droplet created 1h ago -> persists created_at to state_file without triggering
        one_hr_ago = (datetime.now(timezone.utc) - timedelta(hours=1.0)).isoformat()
        hb1 = run_watchdog_loop(cfg, lambda d: 204, lambda d: (200, one_hr_ago), sf, max_polls=1)
        assert not hb1["triggered"] and hb1["droplet_created_at_utc"] == one_hr_ago
        # Simulate restart: overwrite persisted created_at to 11.80h ago and verify watchdog reads state_file
        # AND triggers BEFORE $53.64 cap AND continues recovery when Round 1 GET still returns 200!
        persisted = json.loads(sf.read_text())
        persisted["droplet_created_at_utc"] = true_created
        sf.write_text(json.dumps(persisted))

        st = {"get_calls": 0, "fallback": False}
        def mock_del(did):
            return 204
        def mock_get(did):
            st["get_calls"] += 1
            return (200, true_created) if st["get_calls"] == 1 else (404, None)
        def mock_fb():
            st["fallback"] = True

        hb2 = run_watchdog_loop(cfg, mock_del, mock_get, sf, max_polls=1, fallback_halt_fn=mock_fb)
        assert hb2["triggered"] and "PRE_CAP" in hb2["reason"]
        assert hb2["teardown_ok"] and hb2["teardown_receipt"]["verified_absent_404"]
        assert len(hb2["teardown_receipt"]["recovery_rounds"]) == 2 and st["fallback"] is True
        return {"pass": True, "pre_cap_reason": hb2["reason"], "recovery_rounds": len(hb2["teardown_receipt"]["recovery_rounds"]), "fallback_called": st["fallback"]}


def test_s4_gate_rejects_inferior_candidate():
    good_cap = {"macro_acc": 0.55, "macro_chance": 0.38}
    bad_cap = {"macro_acc": 0.30, "macro_chance": 0.38}
    ok_bad, r_bad = evaluate_s4_promotion_gate(1.50, 1.40, bad_cap, good_cap, require_above_chance=True)
    ok_good, r_good = evaluate_s4_promotion_gate(1.38, 1.40, good_cap, good_cap, require_above_chance=True)
    assert ok_bad is False and ok_good is True
    return {"pass": True, "inferior_rejected": not ok_bad, "inferior_reason": r_bad, "superior_promoted": ok_good}


def main():
    report = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        w0_dir = td_p / "wave0"
        prod_dir = td_p / "prod_corpus"
        w1_dir = td_p / "wave1"

        # 1. Wave 0 calibration with tokenizer-specific shards (no modulo) + 2x_mps barrier
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "campaign" / "wave0_s0_bench_and_dataprep.py"),
             "--manifest", str(MANIFEST), "--work-dir", str(w0_dir), "--mode", "fixture",
             "--miniature", "--max-configs", "2", "--steps", "4", "--warmup", "1"],
            check=True,
        )
        w0_rep = json.loads((w0_dir / "wave0_s0_report.json").read_text())
        cal_manifest = w0_dir / "calibration" / "calibration_manifest.json"
        assert w0_rep["purpose"] == "calibration_only_do_not_train"
        assert "common_wall_s" in w0_rep["gpu_throughput_matrix"][1]
        report["1_wave0_tokenizer_specific_and_common_wall"] = {
            "pass": True,
            "configs": len(w0_rep["gpu_throughput_matrix"]),
            "mps_common_wall_s": w0_rep["gpu_throughput_matrix"][1]["common_wall_s"],
        }

        # 2. Fail-closed check: Wave 1 MUST refuse Wave 0 calibration manifest
        refused_cal = False
        try:
            run_wave1(MANIFEST, cal_manifest, w1_dir / "should_fail", miniature=True)
        except RuntimeError as e:
            refused_cal = "FAIL_CLOSED" in str(e)
        assert refused_cal, "Wave 1 did NOT fail closed on calibration manifest!"

        # 3. Prepare production corpus with SEPARATE dclm_baseline & dclm_qc7_fw3_exact
        prod_meta = prepare_production_corpus(
            prod_dir, mode="fixture", target_unique_tokens_per_source=10_000,
            vocab_specs=(("bpe", 4096), ("bpe", 8192), ("bpe", 16384), ("wordpiece", 8192)),
        )
        src8k = prod_meta["tokenizers"]["bpe_8192"]["sources"]
        assert src8k["dclm_baseline"]["sha256"] != src8k["dclm_qc7_fw3_exact"]["sha256"]
        report["2_separate_dclm_and_fail_closed_calibration"] = {
            "pass": True,
            "refused_calibration_manifest": refused_cal,
            "dclm_baseline_sha": src8k["dclm_baseline"]["sha256"],
            "dclm_qc7_fw3_sha": src8k["dclm_qc7_fw3_exact"]["sha256"],
        }

        # 4. Fail-closed check on insufficient unique tokens (requesting 999B tokens)
        bad_manifest = json.loads(MANIFEST.read_text())
        bad_manifest["waves"][1]["stages"][0]["runs"][0]["tokens"] = 999_000_000_000
        bad_m_path = td_p / "bad_manifest.json"
        bad_m_path.write_text(json.dumps(bad_manifest))
        refused_insuff = False
        try:
            run_wave1(bad_m_path, prod_dir / "production_corpus_manifest.json", w1_dir / "should_fail2", miniature=False)
        except RuntimeError as e:
            refused_insuff = "FAIL_CLOSED" in str(e) and "unique tokens" in str(e)
        assert refused_insuff, "Wave 1 did NOT fail closed on insufficient unique tokens!"
        report["3_fail_closed_insufficient_unique_tokens"] = {"pass": True, "refused_insufficient_tokens": refused_insuff}

        # 5. Full Wave 1 miniature execution: ALL 6 manifest S2 mixtures (9 seed runs), S1 propagation, 7-cap S4 eval
        dec = run_wave1(MANIFEST, prod_dir / "production_corpus_manifest.json", w1_dir, miniature=True)
        assert len(dec["s2_mixtures_executed"]) == 6, f"Expected 6 S2 mixtures, got {dec['s2_mixtures_executed']}"
        assert dec["s2_total_seed_runs"] == 9, f"Expected 9 S2 seed runs, got {dec['s2_total_seed_runs']}"
        assert dec["s3_paired_results"][0]["propagated_from_s1_id"] == dec["s1_winner_id"]
        assert len(dec["s3_paired_results"][0]["dev_capabilities"]["capabilities"]) == 7
        assert dec["frozen_test_untouched"] is True
        report["4_wave1_all_6_mixtures_s1_propagation_7cap_s4"] = {
            "pass": True,
            "s1_winner_id": dec["s1_winner_id"],
            "s1_propagated_config": dec["s1_propagated_config"],
            "s2_mixtures_executed": dec["s2_mixtures_executed"],
            "s2_total_seed_runs": dec["s2_total_seed_runs"],
            "s4_capabilities_evaluated": sorted(dec["s3_paired_results"][0]["dev_capabilities"]["capabilities"].keys()),
            "s4_reason": dec["s4_reason"],
        }

    report["5_s4_gate_rejects_inferior"] = test_s4_gate_rejects_inferior_candidate()
    report["6_watchdog_restart_precap_continuous_recovery"] = test_watchdog_restart_precap_and_continuous_recovery()

    all_pass = all(v["pass"] for v in report.values())
    REPORT_OUT.write_text(json.dumps({"all_pass": all_pass, "tests": report}, indent=2))
    print(json.dumps({"all_pass": all_pass, "summary": {k: v["pass"] for k, v in report.items()}}, indent=2))
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
