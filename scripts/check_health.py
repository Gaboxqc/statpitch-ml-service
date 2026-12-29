"""Look for broken jobs, old results, missing keys and a failing model, and open an issue for each.

    python scripts/check_health.py [--dry-run] [--pretend]

`--dry-run` prints what it finds and touches no issue. `--pretend` breaks seven
things on purpose and runs the real checks on them, to prove that alerts arrive:
old results, a failed job, a missing key, no closing odds, an unknown club, blank
inputs and bad predictions. Their issues say "[Test]", and the next normal run
closes them.

Exits 1 when something could not be checked. A problem it found and reported is
not a failure of this job.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
from datetime import UTC, datetime, timedelta

import pandas as pd

from statpitch import paths
from statpitch.data import odds_api, performance, scores, store
from statpitch.env import load_dotenv
from statpitch.features import pipeline
from statpitch.models import live, release, versions
from statpitch.ops import alerts, health, model_health

log = logging.getLogger("check_health")


def check(now: datetime) -> tuple[health.Findings, list[str]]:
    """Everything found, and the names of what could not be checked."""
    findings, unread = health.check_jobs(health.call_github, now)
    findings |= health.check_results(store.load("matches"), store.load("cups"), now)
    findings |= health.check_odds_key()
    findings |= health.check_mlflow()
    # Results that can't be compared have an issue of their own ("espn").
    unread += [name for name in ("odds-key", "mlflow") if name not in findings]
    try:
        findings |= model_health.check_model(model_inputs(fixtures()))
    except Exception:
        # Whatever is wrong with the model's data, the findings above must be reported.
        log.exception("the model could not be checked")
        unread.append("the model")
    return findings, unread


def fixtures() -> pd.DataFrame:
    return pd.read_parquet(paths.fixtures_file())


def model_inputs(listed: pd.DataFrame) -> model_health.Inputs:
    """Everything the model checks read. It builds the inputs of every match: a minute."""
    # First, because it can fail. The published record, not MLflow, which can be down.
    record = versions.Entry.load(release.ensure_local(live.read().version))
    return model_health.Inputs(
        matches=store.load("matches"),
        odds=store.load("closing_odds"),
        xg=store.load("match_xg"),
        assembled=pipeline.assemble(listed),
        scored=performance.current(scores.load()),
        record=record,
    )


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


#: What `pretend_model` plants, by the name of the check that must notice it.
MODEL_FAULTS = ("source-odds", "unknown-club", "blank-inputs", "accuracy")


def pretend_model(now: datetime) -> health.Findings:
    """Four faults in what the model checks read. Nothing is written."""
    listed = fixtures()
    league = listed["competition_id"].isin(model_health.LEAGUES)
    renamed = listed.loc[league, "home_team"].iloc[0]
    sides = ["home_team", "away_team"]
    listed[sides] = listed[sides].replace(renamed, "Pretend Club")
    inputs = model_inputs(listed)

    season = listed.loc[league, "season"].iloc[0]
    this_season = inputs.matches.loc[inputs.matches["season"] == season, "match_id"]
    upcoming = inputs.assembled.upcoming.copy()
    upcoming[inputs.record.feature_columns] = float("nan")
    findings = model_health.check_model(dataclasses.replace(
        inputs,
        odds=inputs.odds[~inputs.odds["match_id"].isin(this_season)],
        assembled=dataclasses.replace(inputs.assembled, upcoming=upcoming),
        scored=[_bad_score(number, now) for number in range(model_health.WINDOW)],
    ))
    return {f"{alerts.TEST}{key}": findings.get(key) for key in MODEL_FAULTS}


def _bad_score(number: int, now: datetime) -> dict:
    """A match where the model did much worse than the closing odds."""
    return {
        "fixture_id": f"pretend-{number}",
        "competition_id": model_health.LEAGUES[number % len(model_health.LEAGUES)],
        "kickoff_utc": now.isoformat(),
        "model_version": "pretend",
        "log_loss": 1.0 + 0.2 * (number % 2),
        "brier": 0.6,
        "market_log_loss": 0.95,
        "closing_source": scores.CLOSING_SOURCE,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print, touch no issue.")
    parser.add_argument("--pretend", action="store_true", help="Plant seven problems.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()

    now = datetime.now(UTC)
    unread: list[str] = []
    if args.pretend:
        findings = pretend(now) | pretend_model(now)
        missed = [key for key, problem in findings.items() if problem is None]
        if missed or len(findings) != 7:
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
