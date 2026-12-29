"""Look for broken jobs, old results and missing keys, and open an issue for each.

    python scripts/check_health.py [--dry-run] [--pretend]

`--dry-run` prints what it finds and touches no issue. `--pretend` breaks three
things on purpose (old results, a failed job, a missing key) and runs the real
checks on them, to prove that alerts arrive. Their issues say "[Test]", and the
next normal run closes them.

Exits 1 when something could not be checked. A problem it found and reported is
not a failure of this job.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import UTC, datetime, timedelta

import pandas as pd

from statpitch.data import odds_api, store
from statpitch.env import load_dotenv
from statpitch.ops import alerts, health

log = logging.getLogger("check_health")


def check(now: datetime) -> tuple[health.Findings, list[str]]:
    """Everything found, and the names of what could not be checked."""
    findings, unread = health.check_jobs(health.call_github, now)
    findings |= health.check_results(store.load("matches"), store.load("cups"), now)
    findings |= health.check_odds_key()
    findings |= health.check_mlflow()
    # Results that can't be compared have an issue of their own ("espn").
    unread += [name for name in ("odds-key", "mlflow") if name not in findings]
    return findings, unread


def pretend(now: datetime) -> health.Findings:
    """Three problems, made by breaking what the real checks read."""
    matches, cups = store.load("matches"), store.load("cups")
    old = pd.Timestamp(now).tz_convert(None) - timedelta(days=60)
    results = health.check_results(matches[matches["date"] < old], cups, now)

    job = next(job for job in health.JOBS if job.file == "settle-ledger.yml")
    failed = {
        "event": "schedule", "conclusion": "failure", "run_started_at": now.isoformat(),
        "html_url": f"https://github.com/{job.repo}/actions/workflows/{job.file}",
    }
    os.environ.pop(odds_api.ENV_KEY, None)
    planted = {
        "results": results.get("results"),
        job.key: health.judge_job(job, "active", [failed], now),
        **health.check_odds_key(),
    }
    return {f"{alerts.TEST}{key}": problem for key, problem in planted.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print, touch no issue.")
    parser.add_argument("--pretend", action="store_true", help="Plant three problems.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()

    now = datetime.now(UTC)
    unread: list[str] = []
    if args.pretend:
        findings = pretend(now)
        missed = [key for key, problem in findings.items() if problem is None]
        if missed or len(findings) != 3:
            log.error("a planted problem was not noticed: %s", ", ".join(missed) or "unknown")
            return 1
    else:
        findings, unread = check(now)

    for key, problem in findings.items():
        log.info("%s: %s", key, problem.title if problem else "ok")
    if not args.dry_run:
        repo = health.repository()
        alerts.report(findings, health.call_github, repo, now)
        if not args.pretend:
            alerts.close_tests(health.call_github, repo, now)
    if unread:
        log.error("could not check: %s", ", ".join(unread))
    return 1 if unread else 0


if __name__ == "__main__":
    raise SystemExit(main())
