"""Save the coming week's predictions, before their matches start.

    python scripts/save_predictions.py [--dry-run]

Run after anything that rewrites `predictions.parquet`. It adds a line only when
a prediction, its model or its kickoff changed, so running it twice adds nothing.

Without kickoff times it still saves, because a prediction can't be made again
later. Those lines have no kickoff, and matches listed for today are left out.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from statpitch import paths
from statpitch.data import espn
from statpitch.data import saved_predictions as sp
from statpitch.env import load_dotenv

log = logging.getLogger("save_predictions")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Say what is new, write nothing.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()

    path = paths.processed_dir() / "predictions.parquet"
    if not path.exists():
        log.error("no predictions; run scripts/precompute_predictions.py first")
        return 1
    predictions = pd.read_parquet(path)

    # The cups' kickoffs come with their fixture list, so they need no request.
    events, failed = sp.fetch_events(
        sorted(set(predictions["competition_id"].unique()) - set(espn.LEAGUES))
    )
    if failed:
        log.error("no kickoff times for %s", ", ".join(failed))
    starts = sp.kickoffs(events, predictions)
    if paths.fixtures_file().exists():
        starts |= sp.listed_kickoffs(pd.read_parquet(paths.fixtures_file()))

    # Read after the requests, which can take a while: it decides what is too late.
    now = sp.utc_now()
    records = sp.to_records(predictions, starts, sp.load(), now)
    unknown = [r["fixture_id"] for r in records if r["kickoff_utc"] is None]
    if unknown:
        log.warning("%d saved without a kickoff time: %s", len(unknown), ", ".join(unknown))
    _report_unpredicted(set(predictions["fixture_id"]), now)

    if args.dry_run:
        log.info("dry run: would save %d prediction(s)", len(records))
    elif records:
        log.info("saved %d prediction(s) to %s", len(records), sp.append(records, now))
    else:
        log.info("nothing changed; nothing to save")
    return 0


def _report_unpredicted(predicted: set[str], now) -> None:
    """Matches the site answers with its simpler formula, which has no saved line."""
    if not paths.fixtures_file().exists():
        return
    fixtures = pd.read_parquet(paths.fixtures_file())
    today = pd.Timestamp(now.date())
    soon = fixtures[(fixtures["date"] >= today) & (fixtures["date"] <= today + sp.WINDOW)]
    missing = sorted(set(soon["fixture_id"]) - predicted)
    if missing:
        log.warning("%d match(es) have no model prediction: %s", len(missing), ", ".join(missing))


if __name__ == "__main__":
    raise SystemExit(main())
