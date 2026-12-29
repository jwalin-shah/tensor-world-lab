#!/usr/bin/env python3
"""Budget & Hard-Deadline Watchdog with Retry-Backed Teardown and Verification.

Guards:
  1. Maximum GPU budget USD (e.g., $53.64 for Option A or $429.12 for full 96h campaign)
  2. Hard UTC teardown deadline (2027-01-02T18:00:00Z)
  3. Failure recovery: exponential backoff retries on transient API errors + secondary 404 verification.
"""
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional, Tuple


@dataclass
class WatchdogConfig:
    droplet_id: int
    hourly_usd: float = 4.47
    max_budget_usd: float = 53.64
    hard_deadline_utc: str = "2027-01-02T18:00:00Z"
    max_delete_retries: int = 5
    base_backoff_s: float = 0.05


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
    return False, f"OK (${spent:.2f}/${cfg.max_budget_usd:.2f}, { (deadline - now_utc).total_seconds()/3600:.2f}h to deadline)"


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
            attempts.append({"attempt": attempt, "error": str(e)})
        time.sleep(cfg.base_backoff_s * attempt)

    fallback_called = False
    if not deleted and fallback_halt_fn is not None:
        fallback_halt_fn()
        fallback_called = True

    # Independent verification: GET droplet must return 404
    verify_code = get_status_fn(cfg.droplet_id)
    verified_absent = (verify_code == 404)
    return (deleted and verified_absent), {
        "droplet_id": cfg.droplet_id,
        "deleted": deleted,
        "verified_absent_404": verified_absent,
        "verify_http_code": verify_code,
        "attempts": attempts,
        "fallback_halt_called": fallback_called,
    }
