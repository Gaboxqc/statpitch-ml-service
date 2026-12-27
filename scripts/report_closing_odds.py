"""Did every match Pinnacle priced get a price within 3 hours of kickoff?

    python scripts/report_closing_odds.py [--days 7]

Reads the saved files only: no key, no network, no credits.
"""

from __future__ import annotations

import argparse
import calendar
from datetime import timedelta

import pandas as pd

from statpitch import paths
from statpitch.data import closing_odds, odds_api


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7, help="How many days back to look.")
    args = parser.parse_args(argv)

    now = closing_odds.utc_now()
    records = closing_odds.load()
    daily_path = paths.live_odds_file()
    daily = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()
    table = closing_odds.coverage(records, daily, now - timedelta(days=args.days), now)

    if table.empty:
        print(f"No match that Pinnacle priced kicked off in the last {args.days} day(s).")
    for day, matches in table.groupby(table["kickoff"].map(lambda k: k.date())):
        print(f"{day}: {int(matches['covered'].sum())} of {len(matches)} within 3 hours")
        for row in matches.itertuples():
            print(
                f"  {'ok  ' if row.covered else 'MISS'} {row.kickoff:%H:%M} "
                f"{row.hours_before:5.2f} h before  {row.competition_id}  {row.home} v {row.away}"
            )

    month = f"{now:%Y-%m}"
    used = [
        r["credits_used"] for r in records
        if r["captured_at"].startswith(month) and r["credits_used"] is not None
    ]
    if used:
        # Only a rough course: matches are not spread evenly over a month.
        days = calendar.monthrange(now.year, now.month)[1]
        passed = now.day - 1 + now.hour / 24
        course = f", on course for {used[-1] / passed * days:.0f}" if passed >= 1 else ""
        print(f"Credits used in {month}: {used[-1]} of {odds_api.MONTHLY_CREDITS}{course}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
