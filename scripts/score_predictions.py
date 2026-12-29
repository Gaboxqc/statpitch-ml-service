"""Score finished matches against the predictions saved before them.

    python scripts/score_predictions.py [--dry-run]

Run after `refresh_results`. It adds a line only for a match that has a new or
corrected result, so running it twice adds nothing.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from statpitch import decision_config, paths
from statpitch.data import closing_odds, scores, store
from statpitch.data import saved_predictions as sp

log = logging.getLogger("score_predictions")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Say what is new, write nothing.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    now = sp.utc_now()
    fixtures = paths.fixtures_file()
    report = scores.score_finished(
        sp.load(),
        store.load("matches"),
        store.load("closing_odds"),
        pd.read_parquet(fixtures) if fixtures.exists() else pd.DataFrame(),
        scores.load(),
        decision_config.config().devig_method,
        now,
        cups=store.load("cups"),
        own_prices=closing_odds.load(),
    )
    for problem, matches in (
        ("finished without a prediction saved before kickoff", report.unpredicted),
        (f"still have no result {scores.OVERDUE.days} days after kickoff", report.overdue),
    ):
        if matches:
            log.warning("%d match(es) %s: %s", len(matches), problem, ", ".join(sorted(matches)))

    if args.dry_run:
        log.info("dry run: would add %d line(s)", len(report.records))
    elif report.records:
        path = scores.append(report.records, now)
        log.info("added %d line(s) to %s", len(report.records), path)
    else:
        log.info("no new results to score")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
