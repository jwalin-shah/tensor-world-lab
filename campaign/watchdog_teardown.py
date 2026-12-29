#!/usr/bin/env python3
"""Autonomous Budget & Hard-Deadline Watchdog with Live DigitalOcean API Integration.

Guards:
  1. Maximum GPU budget USD (e.g., $53.64 for Option A or $429.12 for full 96h campaign)
  2. Hard UTC teardown deadline (2027-01-02T18:00:00Z)
  3. Live DigitalOcean API v2 DELETE + GET 404 verification with exponential backoff retries
  4. Persistent autonomous monitoring loop + JSON heartbeat state file (never logs secrets)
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple


@dataclass
class WatchdogConfig:
    droplet_id: int
    hourly_usd: float = 4.47
    max_budget_usd: float = 53.64
    hard_deadline_utc: str = "2027-01-02T18:00:00Z"
    max_delete_retries: int = 5
    base_backoff_s: float = 1.0
    poll_interval_s: float = 60.0


def evaluate_trigger(
    elapsed_hours: float,
    now_utc: datetime,
    cfg: WatchdogConfig,
) -> Tuple[bool, str]:
    spent = elapsed_hours * cfg.hourly_usd
    deadline = datetime.fromisoformat(cfg.hard_deadline_utc.replace("Z", "+00:00"))
    if spent >= cfg.max_budget_usd:
        return True, f"BUDGET_CAP_REACHED (${spent:.2f} >= ${cfg.max_budget_usd:.2f})"
    if now_utc >= deadline:
        return True, f"HARD_DEADLINE_REACHED ({now_utc.isoformat()} >= {deadline.isoformat()})"
    return False, f"OK (${spent:.2f}/${cfg.max_budget_usd:.2f}, {(deadline - now_utc).total_seconds()/3600:.2f}h to deadline)"


def make_live_do_handlers(token: str) -> Tuple[Callable[[int], int], Callable[[int], int]]:
    """Create live DigitalOcean API v2 DELETE and GET status handlers using DO_TOKEN."""
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def _req(method: str, droplet_id: int) -> int:
        url = f"https://api.digitalocean.com/v2/droplets/{droplet_id}"
        req = urllib.request.Request(url, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return int(resp.status)
        except urllib.error.HTTPError as e:
            return int(e.code)

    return (lambda did: _req("DELETE", did)), (lambda did: _req("GET", did))


def execute_teardown_with_recovery(
    cfg: WatchdogConfig,
    delete_fn: Callable[[int], int],
    get_status_fn: Callable[[int], int],
    fallback_halt_fn: Optional[Callable[[], None]] = None,
) -> Tuple[bool, dict]:
    """Delete droplet with bounded retries, fallback halt on repeated failure, and 404 verification."""
    attempts = []
    deleted = False
    for attempt in range(1, cfg.max_delete_retries + 1):
        try:
            code = delete_fn(cfg.droplet_id)
            attempts.append({"attempt": attempt, "http_code": code})
            if code in (200, 202, 204, 404):
                deleted = True
                break
        except Exception as e:
            attempts.append({"attempt": attempt, "error": str(e)[:120]})
        time.sleep(cfg.base_backoff_s * attempt)

    fallback_called = False
    if not deleted and fallback_halt_fn is not None:
        fallback_halt_fn()
        fallback_called = True

    verify_code = -1
    for _ in range(3):
        try:
            verify_code = get_status_fn(cfg.droplet_id)
            if verify_code == 404:
                break
        except Exception:
            pass
        time.sleep(cfg.base_backoff_s)

    verified_absent = verify_code == 404
    return (deleted and verified_absent), {
        "droplet_id": cfg.droplet_id,
        "deleted": deleted,
        "verified_absent_404": verified_absent,
        "verify_http_code": verify_code,
        "attempts": attempts,
        "fallback_halt_called": fallback_called,
    }


def run_watchdog_loop(
    cfg: WatchdogConfig,
    delete_fn: Callable[[int], int],
    get_status_fn: Callable[[int], int],
    state_file: Path,
    started_at_utc: Optional[datetime] = None,
    max_polls: Optional[int] = None,
    fallback_halt_fn: Optional[Callable[[], None]] = None,
) -> dict:
    """Autonomous monitoring loop: polls until budget/deadline triggers teardown or droplet disappears."""
    start_dt = started_at_utc or datetime.now(timezone.utc)
    polls = 0
    while True:
        polls += 1
        now_dt = datetime.now(timezone.utc)
        elapsed_h = (now_dt - start_dt).total_seconds() / 3600.0
        triggered, reason = evaluate_trigger(elapsed_h, now_dt, cfg)
        hb = {
            "poll": polls,
            "timestamp_utc": now_dt.isoformat(),
            "droplet_id": cfg.droplet_id,
            "elapsed_hours": round(elapsed_h, 4),
            "triggered": triggered,
            "reason": reason,
        }
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(hb, indent=2))

        if triggered:
            ok, rec = execute_teardown_with_recovery(cfg, delete_fn, get_status_fn, fallback_halt_fn)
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
    ap.add_argument("--hard-deadline-utc", default="2027-01-02T18:00:00Z")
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
        hard_deadline_utc=args.hard_deadline_utc,
        poll_interval_s=args.poll_interval_s,
    )
    del_fn, get_fn = make_live_do_handlers(token)
    fb = (lambda: subprocess.run(["shutdown", "-h", "now"], check=False)) if args.fallback_local_shutdown else None
    result = run_watchdog_loop(cfg, del_fn, get_fn, Path(args.state_file), fallback_halt_fn=fb)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
