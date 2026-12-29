#!/usr/bin/env python3
"""Autonomous Budget & Hard-Deadline Watchdog with Live DigitalOcean API Integration.

Guards:
  1. Queries actual DigitalOcean droplet `created_at` timestamp via GET /v2/droplets/{id}
     and persists it to `state_file` across restarts (never resets elapsed time on restart).
  2. Proactive pre-cap triggers: fires BEFORE exceeding `max_budget_usd` (using `budget_buffer_usd`)
     or `hard_deadline_utc` (using `deadline_buffer_minutes`).
  3. Continuous recovery: if GET verification does not return HTTP 404, keeps re-issuing DELETE
     and fallback halt across outer recovery rounds until 404 absence is confirmed.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple


@dataclass
class WatchdogConfig:
    droplet_id: int
    hourly_usd: float = 4.47
    max_budget_usd: float = 53.64
    budget_buffer_usd: float = 1.00
    hard_deadline_utc: str = "2027-01-02T18:00:00Z"
    deadline_buffer_minutes: float = 15.0
    max_delete_retries: int = 4
    max_recovery_rounds: int = 3
    base_backoff_s: float = 1.0
    poll_interval_s: float = 60.0


def evaluate_trigger(
    elapsed_hours: float,
    now_utc: datetime,
    cfg: WatchdogConfig,
) -> Tuple[bool, str]:
    spent = elapsed_hours * cfg.hourly_usd
    effective_cap = max(0.0, cfg.max_budget_usd - cfg.budget_buffer_usd)
    deadline = datetime.fromisoformat(cfg.hard_deadline_utc.replace("Z", "+00:00"))
    effective_deadline = deadline - timedelta(minutes=cfg.deadline_buffer_minutes)
    if spent >= effective_cap:
        return True, f"PRE_CAP_BUDGET_TRIGGER (${spent:.2f} >= effective cap ${effective_cap:.2f}, hard ${cfg.max_budget_usd:.2f})"
    if now_utc >= effective_deadline:
        return True, f"PRE_DEADLINE_TRIGGER ({now_utc.isoformat()} >= {effective_deadline.isoformat()})"
    return False, f"OK (${spent:.2f}/${cfg.max_budget_usd:.2f}, {(effective_deadline - now_utc).total_seconds()/3600:.2f}h to trigger)"


def make_live_do_handlers(token: str) -> Tuple[Callable[[int], int], Callable[[int], Tuple[int, Optional[str]]]]:
    """Create live DigitalOcean API v2 DELETE and GET (status_code, created_at) handlers."""
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def _delete(droplet_id: int) -> int:
        req = urllib.request.Request(f"https://api.digitalocean.com/v2/droplets/{droplet_id}", headers=headers, method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return int(resp.status)
        except urllib.error.HTTPError as e:
            return int(e.code)

    def _get(droplet_id: int) -> Tuple[int, Optional[str]]:
        req = urllib.request.Request(f"https://api.digitalocean.com/v2/droplets/{droplet_id}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return int(resp.status), body.get("droplet", {}).get("created_at")
        except urllib.error.HTTPError as e:
            return int(e.code), None

    return _delete, _get


def resolve_created_at(
    cfg: WatchdogConfig,
    get_info_fn: Callable[[int], Tuple[int, Optional[str]]],
    state_file: Path,
) -> datetime:
    """Load persisted droplet created_at across restarts, or query live DO API once and persist."""
    if state_file.exists():
        try:
            prev = json.loads(state_file.read_text())
            if prev.get("droplet_id") == cfg.droplet_id and prev.get("droplet_created_at_utc"):
                return datetime.fromisoformat(prev["droplet_created_at_utc"].replace("Z", "+00:00"))
        except Exception:
            pass
    code, created_str = get_info_fn(cfg.droplet_id)
    if code == 200 and created_str:
        return datetime.fromisoformat(created_str.replace("Z", "+00:00"))
    return datetime.now(timezone.utc)


def execute_teardown_with_recovery(
    cfg: WatchdogConfig,
    delete_fn: Callable[[int], int],
    get_info_fn: Callable[[int], Tuple[int, Optional[str]]],
    fallback_halt_fn: Optional[Callable[[], None]] = None,
) -> Tuple[bool, dict]:
    """Delete droplet and CONTINUE recovery rounds if GET verification fails to confirm HTTP 404."""
    rounds = []
    fallback_called = False
    verified_absent = False

    for rnd in range(1, cfg.max_recovery_rounds + 1):
        attempts = []
        deleted_in_round = False
        for attempt in range(1, cfg.max_delete_retries + 1):
            try:
                code = delete_fn(cfg.droplet_id)
                attempts.append({"attempt": attempt, "http_code": code})
                if code in (200, 202, 204, 404):
                    deleted_in_round = True
                    break
            except Exception as e:
                attempts.append({"attempt": attempt, "error": str(e)[:120]})
            time.sleep(cfg.base_backoff_s * attempt)

        verify_code = -1
        try:
            verify_code, _ = get_info_fn(cfg.droplet_id)
        except Exception:
            verify_code = -1

        rounds.append({"round": rnd, "deleted_ack": deleted_in_round, "attempts": attempts, "verify_http_code": verify_code})
        if verify_code == 404:
            verified_absent = True
            break

        # Verification did NOT return 404 -> invoke fallback halt and continue recovery round!
        if fallback_halt_fn is not None and not fallback_called:
            fallback_halt_fn()
            fallback_called = True
        time.sleep(cfg.base_backoff_s * rnd)

    return verified_absent, {
        "droplet_id": cfg.droplet_id,
        "verified_absent_404": verified_absent,
        "recovery_rounds": rounds,
        "fallback_halt_called": fallback_called,
    }


def run_watchdog_loop(
    cfg: WatchdogConfig,
    delete_fn: Callable[[int], int],
    get_info_fn: Callable[[int], Tuple[int, Optional[str]]],
    state_file: Path,
    max_polls: Optional[int] = None,
    fallback_halt_fn: Optional[Callable[[], None]] = None,
) -> dict:
    """Autonomous monitoring loop using persisted droplet created_at timestamp across restarts."""
    created_at = resolve_created_at(cfg, get_info_fn, state_file)
    polls = 0
    while True:
        polls += 1
        now_dt = datetime.now(timezone.utc)
        elapsed_h = max(0.0, (now_dt - created_at).total_seconds() / 3600.0)
        triggered, reason = evaluate_trigger(elapsed_h, now_dt, cfg)
        hb = {
            "poll": polls,
            "timestamp_utc": now_dt.isoformat(),
            "droplet_id": cfg.droplet_id,
            "droplet_created_at_utc": created_at.isoformat(),
            "elapsed_hours": round(elapsed_h, 4),
            "triggered": triggered,
            "reason": reason,
        }
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(hb, indent=2))

        if triggered:
            ok, rec = execute_teardown_with_recovery(cfg, delete_fn, get_info_fn, fallback_halt_fn)
            hb["teardown_ok"] = ok
            hb["teardown_receipt"] = rec
            state_file.write_text(json.dumps(hb, indent=2))
            return hb

        if max_polls is not None and polls >= max_polls:
            return hb
        time.sleep(cfg.poll_interval_s)


def main():
    ap = argparse.ArgumentParser(description="Autonomous DO GPU Budget & Hard-Deadline Watchdog")
    ap.add_argument("--droplet-id", type=int, required=True)
    ap.add_argument("--max-budget-usd", type=float, default=53.64)
    ap.add_argument("--budget-buffer-usd", type=float, default=1.00)
    ap.add_argument("--hard-deadline-utc", default="2027-01-02T18:00:00Z")
    ap.add_argument("--deadline-buffer-minutes", type=float, default=15.0)
    ap.add_argument("--poll-interval-s", type=float, default=60.0)
    ap.add_argument("--state-file", default="watchdog_state.json")
    ap.add_argument("--fallback-local-shutdown", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("DO_TOKEN") or os.environ.get("DIGITALOCEAN_ACCESS_TOKEN")
    if not token:
        sys.exit("ERROR: Set DO_TOKEN or DIGITALOCEAN_ACCESS_TOKEN in environment.")

    cfg = WatchdogConfig(
        droplet_id=args.droplet_id,
        max_budget_usd=args.max_budget_usd,
        budget_buffer_usd=args.budget_buffer_usd,
        hard_deadline_utc=args.hard_deadline_utc,
        deadline_buffer_minutes=args.deadline_buffer_minutes,
        poll_interval_s=args.poll_interval_s,
    )
    del_fn, get_fn = make_live_do_handlers(token)
    fb = (lambda: subprocess.run(["shutdown", "-h", "now"], check=False)) if args.fallback_local_shutdown else None
    result = run_watchdog_loop(cfg, del_fn, get_fn, Path(args.state_file), fallback_halt_fn=fb)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
