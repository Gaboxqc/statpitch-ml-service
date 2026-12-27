"""Save prices for the matches about to start.

    python scripts/collect_closing_odds.py [--dry-run]

Started every 30 minutes by the timer in `ops/odds-timer`. Kickoff times are free
to ask for, so a run with nothing about to start costs no credits. `--dry-run`
stops before buying.

Exits 1 when a price that was needed couldn't be saved, so the run shows red on
GitHub. The next start, 30 minutes later, tries again.
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from statpitch import paths
from statpitch.data import closing_odds, odds_api
from statpitch.data import football_data_live as live
from statpitch.env import load_dotenv

log = logging.getLogger("collect_closing_odds")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Say what is due, buy nothing.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()

    if not odds_api.configured():
        log.error("%s is not set", odds_api.ENV_KEY)
        return 1

    now = closing_odds.utc_now()
    budget = odds_api.Budget(reserve=closing_odds.RESERVE)
    saved = closing_odds.load()

    due: dict[str, list[dict]] = {}
    unreachable: list[str] = []
    for competition_id in odds_api.SPORT_KEYS:
        # Never cached: a kickoff can move on the day.
        events = odds_api.fetch_events(competition_id, budget=budget, max_age=0)
        if events is None:
            unreachable.append(competition_id)
            continue
        waiting = closing_odds.needs_price(events, saved, now)
        if waiting:
            due[competition_id] = waiting
            log.info(
                "%s: %d match(es) about to start without a recent price: %s",
                competition_id, len(waiting),
                ", ".join(f"{e.get('home_team')} v {e.get('away_team')}" for e in waiting),
            )
    if unreachable:
        log.error("could not read kickoff times for %s", ", ".join(unreachable))
    if not due:
        log.info("nothing to buy; budget: %s", json.dumps(budget.describe()))
        return 1 if unreachable else 0
    if args.dry_run:
        log.info("dry run: would spend %d credit(s) on %s", len(due), ", ".join(due))
        return 1 if unreachable else 0

    fixtures_path = paths.fixtures_file()
    fixtures = pd.read_parquet(fixtures_path) if fixtures_path.exists() else None

    failed: list[str] = []
    records: list[dict] = []
    for competition_id, waiting in due.items():
        payload = odds_api.fetch_odds(competition_id, budget=budget)
        if payload is None:
            failed.append(competition_id)
            continue
        priced = odds_api.parse_odds(
            payload, competition_id, cid=live.capture_id(now), captured_at=now
        )
        keyed = priced.iloc[0:0].assign(fixture_id=None)
        if fixtures is not None and not priced.empty:
            # Names are matched over every upcoming match, not only the ones about
            # to start: with few names to choose from, a wrong match looks unique.
            resolutions = live.resolve_all(priced, fixtures)
            keyed, _ = live.attach_fixture_ids(
                priced, fixtures, {c: r.mapping for c, r in resolutions.items()}
            )
        found = closing_odds.to_records(
            keyed, priced, payload, now=now, credits_used=budget.used
        )
        records += found
        # Not a failure of this job: no bookmaker offers a price to save.
        priced_ids = {r["event_id"] for r in found}
        for event in waiting:
            if event.get("id") not in priced_ids:
                log.warning(
                    "%s: no bookmaker prices %s v %s",
                    competition_id, event.get("home_team"), event.get("away_team"),
                )

    if records:
        path = closing_odds.append(records, now)
        log.info("saved %d match(es) to %s", len(records), path)
    for record in records:
        if record["fixture_id"] is None:
            log.warning(
                "%s: %s v %s is not matched to a fixture; saved without one",
                record["competition_id"], record["home"], record["away"],
            )
    log.info("budget: %s", json.dumps(budget.describe()))
    if failed:
        log.error("could not buy prices for %s", ", ".join(failed))
    return 1 if failed or unreachable else 0


if __name__ == "__main__":
    raise SystemExit(main())
