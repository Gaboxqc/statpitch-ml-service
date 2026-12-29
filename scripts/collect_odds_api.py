"""Capture 1X2 prices from The Odds API, daily.

    python scripts/collect_odds_api.py [--dry-run] [--markets h2h totals spreads]

Why this exists alongside `collect_live_odds.py`
================================================

football-data.co.uk is free and keyless and covers the five leagues, but it
publishes **one matchday block at a time**: between blocks it lists nothing but
matches already played, so midweek there is no price for anything. It also never
covered the cups.

This fills both gaps, and carries one thing football-data.co.uk does not.

**Pinnacle.** MODEL_CARD §5's +0.51% CLV (t=+7.53 clustered, five pre-break
seasons, 7,790 matches) is defined on Pinnacle-referenced selections, and Phase C
recorded the blocker as *"Pinnacle is not published in the live fixture feed"* —
so the only rule with multi-season evidence could be measured backwards and never
traded forwards. This API publishes Pinnacle. That removes the blocker Phase C
named; it does not by itself fit the config, which stays a deliberate decision.

The budget, which is the whole design constraint
================================================

500 credits a **month**. Billing is per request per market per region — not per
fixture — so twenty fixtures cost exactly what one does, and the cost is driven
entirely by how many competitions x markets are asked for.

    this sweep, 1X2, competitions playing within 3 days   156-226/month
    near kickoff, 1X2 (`collect_closing_odds.py`)         182-235/month
                                                          338-461/month

Those are real kickoff times of 16 competitions, April and September 2026 to
January 2027, replayed. Totals and handicaps on match days would add 200 to 270 a
month and break the budget, so they are no longer bought.

Two free questions are asked before any credit is spent, and between them they
are what makes a daily sweep affordable at all:

**Is it being played?** `/events` costs nothing. Five of twelve competitions had
no upcoming fixture when this was written; asking about them anyway would have
burned 150 credits a month to learn that a cup is out of season.

**Is it being played soon?** The same free payload carries kickoff times. A
bookmaker opens a market roughly a week out, so a request for a fixture beyond
that is charged in full and returns a board nobody has priced — and would be
charged again tomorrow. `PRICING_HORIZON_DAYS` cuts those, and fixtures outside
it are not left blank: `build_card` prices them at `1/p_model` and marks them
`pricing="model"`.

The keyless source runs first
============================

`capture-odds.yml` runs `collect_live_odds.py` before this. That is deliberate
ordering rather than habit: football-data.co.uk is free and unmetered, so every
price it publishes is one this script does not have to justify.

It does NOT make this script redundant for the leagues it covers, and the reason
is Pinnacle. It is the reference MODEL_CARD §5's finding is defined on and the
free feed does not carry it, so dropping a league here because the free source
priced it would silently disable the only tier with measurement behind it.

When it fails
=============

It exits 1 when requests failed and not one price was bought, for example because
the key was refused. That used to pass for a day without matches. When only some
competitions fail, the prices of the others are saved and it exits 0, because the
day's picks are recorded only after a capture that worked.
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from statpitch import paths
from statpitch.data import football_data_live as live
from statpitch.data import odds_api
from statpitch.env import load_dotenv

log = logging.getLogger("collect_odds_api")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report, write nothing.")
    parser.add_argument(
        "--markets", nargs="+", default=None,
        help="Ask for these instead of 1X2. Each one costs a credit per competition.",
    )
    parser.add_argument(
        "--competitions", nargs="+", default=None,
        help="Limit to these competition ids.",
    )
    parser.add_argument(
        "--horizon-days", type=int, default=odds_api.PRICING_HORIZON_DAYS,
        help=(
            "Only pay for competitions playing within this many days. "
            "-1 asks for everything upcoming, which is what the budget cannot "
            "afford daily."
        ),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()

    if not odds_api.configured():
        log.error(
            "%s is not set. Put it in .env — see .env.example.", odds_api.ENV_KEY
        )
        return 1

    fixtures_path = paths.fixtures_file()
    fixtures = pd.read_parquet(fixtures_path) if fixtures_path.exists() else None
    if fixtures is None:
        log.warning("no fixture list — prices can't be matched to fixtures")

    budget = odds_api.Budget()
    # The free capture runs just before this one, usually in the same minute.
    # Under the same id, `append_snapshot` takes these rows for a repeat of it and
    # drops them. The suffix also sorts them last, so the card reads the price
    # that carries Pinnacle.
    cid = f"{live.capture_id()}-paid"
    wanted = args.competitions or list(odds_api.SPORT_KEYS)

    # /events is free, so find out where the fixtures are before spending
    # anything. Asking a cup that is not being played costs a credit and learns
    # nothing.
    with_events: list[str] = []
    too_far: dict[str, str] = {}
    failed: list[str] = []
    for competition_id in wanted:
        events = odds_api.fetch_events(competition_id, budget=budget)
        if events is None:
            failed.append(competition_id)
        if not events:
            continue
        if args.horizon_days >= 0 and not odds_api.worth_a_credit(
            events, horizon_days=args.horizon_days
        ):
            kickoff = odds_api.next_kickoff(events)
            too_far[competition_id] = kickoff.isoformat() if kickoff else "?"
            continue
        with_events.append(competition_id)

    if too_far:
        # Not a failure. A bookmaker opens a market about a week out, so these
        # have no board to buy — and `build_card` prices their fixtures at
        # 1/p_model in the meantime, marked `pricing="model"`.
        log.info(
            "%d competition(s) beyond the %d-day pricing horizon, skipped before "
            "spending: %s",
            len(too_far), args.horizon_days, json.dumps(too_far),
        )
    log.info(
        "%d/%d competition(s) are within the horizon (asking cost nothing): %s",
        len(with_events), len(wanted), ", ".join(with_events) or "none",
    )
    if failed:
        log.error("could not read kickoff times for %s", ", ".join(failed))
    if not with_events:
        if failed:
            return 1
        log.info("nothing playing soon anywhere; no credits spent")
        return 0

    frames: list[pd.DataFrame] = []
    plan: dict[str, list[str]] = {}
    for competition_id in with_events:
        markets = tuple(args.markets) if args.markets else odds_api.DAILY_MARKETS
        plan[competition_id] = list(markets)
        payload = odds_api.fetch_odds(competition_id, markets=markets, budget=budget)
        if payload is None and not budget.exhausted:
            # Stopping at the reserve is a decision, not a failure, and the health
            # check reports low credits by itself.
            failed.append(competition_id)
            log.error("could not buy prices for %s", competition_id)
        if not payload:
            continue
        frame = odds_api.parse_odds(payload, competition_id, cid=cid)
        if not frame.empty:
            frames.append(frame)
            log.info(
                "%s — %d selection row(s) over %d fixture(s), markets %s",
                competition_id, len(frame),
                frame.drop_duplicates(subset=["fd_home", "fd_away"]).shape[0],
                ",".join(markets),
            )

    log.info("plan: %s", json.dumps(plan))
    log.info("budget: %s", json.dumps(budget.describe()))

    if not frames:
        log.warning("no prices returned; nothing to write")
        return 1 if failed else 0

    priced = pd.concat(frames, ignore_index=True)

    resolutions = live.resolve_all(priced, fixtures) if fixtures is not None else {}
    for competition_id, resolution in sorted(resolutions.items()):
        if resolution.unmatched:
            log.warning(
                "%s: %d club(s) unmatched — their prices cannot be keyed to a "
                "fixture: %s",
                competition_id, len(resolution.unmatched),
                ", ".join(resolution.unmatched),
            )
    mapping = {c: r.mapping for c, r in resolutions.items()}
    keyed, stats = live.attach_fixture_ids(priced, fixtures, mapping)
    log.info("keyed %d/%d row(s): %s", stats["keyed"], stats["priced"], json.dumps(stats))

    if args.dry_run:
        log.info("dry run — nothing written")
        return 0

    if keyed.empty:
        log.warning("nothing keyed to a fixture; not appending")
        return 0

    paths.ensure_dirs()
    destination, appended = live.append_snapshot(keyed)
    log.info("appended %d row(s) to %s", appended, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
