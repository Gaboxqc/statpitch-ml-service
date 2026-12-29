"""Prices saved close to kickoff, for judging picks against the closing price.

The daily capture runs around midday, so an evening match gets its last price six
to ten hours early. `closing-odds.yml` starts every 30 minutes and buys a
competition's prices only when one of its matches is about to start.

One purchase returns every upcoming match of a competition for one credit. So a
price bought for a 15:00 kickoff is also saved for the 17:30 one, and nothing
more is bought for that match: it is already within `WINDOW`.

These prices have their own monthly file instead of `live_odds.parquet`. That
file is rewritten whole at every save, and several saves a day would swell the
repository. Here one match is one line, and lines are only ever added.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from statpitch import paths

log = logging.getLogger(__name__)

#: A price counts as close to kickoff if it was saved at most this long before.
WINDOW = timedelta(hours=3)

#: Buy once a match starts within this long. Twice the timer's 30 minutes, so
#: every match gets a second chance when one start fails.
LOOKAHEAD = timedelta(minutes=60)

#: The daily job stops at `odds_api.DEFAULT_RESERVE`. This one may go lower,
#: because a price near kickoff can't be bought later.
RESERVE = 10

_SELECTIONS = ("home", "draw", "away")

#: Competitions whose closing price is the one saved here. No archive publishes
#: one for a cup. Each also needs a source for its results (`espn.LEAGUES`), or a
#: pick on it could never be settled.
CUPS = ("UEFA.UCL", "UEFA.UEL", "UEFA.UECL", "GER.DFB_POKAL")


def month_file(when: datetime, directory: Path | None = None) -> Path:
    return (directory or paths.closing_odds_dir()) / f"{when:%Y-%m}.jsonl"


def load(directory: Path | None = None) -> list[dict]:
    """Every saved record, oldest first."""
    folder = directory or paths.closing_odds_dir()
    records: list[dict] = []
    for path in sorted(folder.glob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            records.extend(json.loads(line) for line in lines if line.strip())
    return records


def _utc(stamp: object) -> datetime | None:
    parsed = pd.to_datetime(stamp, utc=True, errors="coerce")
    return None if pd.isna(parsed) else parsed.to_pydatetime()


def closing_price(
    records: list[dict], fixture_id: str, kickoff: datetime
) -> dict | None:
    """The last price saved for a match within `WINDOW` of its kickoff, or None.

    `kickoff` is the one published with the result, not the one on the record. A
    match brought forward would otherwise close at a price taken during play.
    """
    usable = [
        (when, record) for record in records
        if record["fixture_id"] == fixture_id
        and record["average"] and record["best"]
        and (when := _utc(record["captured_at"])) is not None
        and kickoff - WINDOW <= when < kickoff
    ]
    return max(usable, key=lambda pair: pair[0])[1] if usable else None


def needs_price(events: list[dict], records: list[dict], now: datetime) -> list[dict]:
    """The matches about to start that have no price from the last 3 hours.

    Kickoff comes from `events`, asked for on every run, not from the saved
    record: a match moved to later today needs a new price.
    """
    captured: dict[str, datetime] = {}
    for record in records:
        when = _utc(record["captured_at"])
        if when is not None:
            event_id = str(record["event_id"])
            captured[event_id] = max(when, captured.get(event_id, when))

    waiting = []
    for event in events:
        kickoff = _utc(event.get("commence_time"))
        if kickoff is None or not now < kickoff <= now + LOOKAHEAD:
            continue
        last = captured.get(str(event.get("id")))
        if last is None or kickoff - last > WINDOW:
            waiting.append(event)
    return waiting


def to_records(
    keyed: pd.DataFrame,
    priced: pd.DataFrame,
    payload: list[dict],
    *,
    now: datetime,
    credits_used: int | None,
) -> list[dict]:
    """One record per match that starts within `WINDOW`.

    `priced` is every parsed price and `keyed` the part matched to our fixture
    list. A match whose club isn't recognised is kept with `fixture_id` null: the
    name can be fixed later, the price can't be bought again.
    """
    if priced.empty:
        return []
    fixture_ids = {
        (row.fd_home, row.fd_away): row.fixture_id
        for row in keyed.itertuples()
    }
    event_ids = {
        (str(e.get("home_team") or "").strip(), str(e.get("away_team") or "").strip(),
         _utc(e.get("commence_time"))): e.get("id")
        for e in payload
    }
    records = []
    for (home, away, kickoff), rows in priced[priced["market"] == "1x2"].groupby(
        ["fd_home", "fd_away", "kickoff_utc"], sort=False
    ):
        starts = kickoff.tz_localize("UTC").to_pydatetime()
        if not now < starts <= now + WINDOW:
            continue
        by_selection = rows.set_index("selection")

        def prices(column: str, table: pd.DataFrame = by_selection) -> dict | None:
            # A book that quotes only two of the three can't be compared with
            # anything, so it counts as no price.
            quotes = {
                name: float(table.at[name, column])
                for name in _SELECTIONS
                if name in table.index and pd.notna(table.at[name, column])
            }
            return quotes if len(quotes) == len(_SELECTIONS) else None

        records.append({
            "fixture_id": fixture_ids.get((home, away)),
            "competition_id": str(rows["competition_id"].iloc[0]),
            "event_id": event_ids.get((home, away, starts)),
            "home": home,
            "away": away,
            "kickoff_utc": starts.isoformat(timespec="seconds"),
            "captured_at": now.isoformat(timespec="seconds"),
            "pinnacle": prices("odds_pinnacle"),
            "average": prices("odds_avg"),
            "best": prices("odds_max"),
            "books": int(rows["n_books"].max()),
            "credits_used": credits_used,
        })
    return records


def append(records: list[dict], now: datetime, directory: Path | None = None) -> Path:
    """Add records to the month's file. Existing lines are never touched."""
    path = month_file(now, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def coverage(
    records: list[dict], daily: pd.DataFrame, since: datetime, now: datetime
) -> pd.DataFrame:
    """Every match Pinnacle priced that kicked off in the period, and how late.

    `daily` is `live_odds.parquet`. A match Pinnacle priced there and nowhere
    near kickoff is a miss, which the near-kickoff file alone can't show.
    """
    rows = [
        {
            "competition_id": r["competition_id"], "home": r["home"], "away": r["away"],
            "kickoff": _utc(r["kickoff_utc"]), "captured": _utc(r["captured_at"]),
        }
        for r in records if r["pinnacle"]
    ]
    if not daily.empty:
        seen = daily[
            (daily["market"] == "1x2") & daily["odds_pinnacle"].notna()
            & daily["kickoff_utc"].notna()
        ].drop_duplicates(["capture_id", "competition_id", "fd_home", "fd_away"])
        rows += [
            {
                "competition_id": r.competition_id, "home": r.fd_home, "away": r.fd_away,
                "kickoff": _utc(r.kickoff_utc), "captured": _utc(r.captured_at),
            }
            for r in seen.itertuples()
        ]
    columns = ["competition_id", "home", "away", "kickoff", "hours_before", "covered"]
    if not rows:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(rows).sort_values("captured")
    match = ["competition_id", "home", "away"]
    # A postponed match keeps its clubs and changes its date, so the kickoff in
    # the newest price is the true one.
    frame["kickoff"] = frame.groupby(match)["kickoff"].transform("last")
    frame = frame[(frame["kickoff"] >= since) & (frame["kickoff"] <= now)]
    frame = frame[frame["captured"] < frame["kickoff"]].drop_duplicates(match, keep="last")
    if frame.empty:
        return pd.DataFrame(columns=columns)
    early = frame["kickoff"] - frame["captured"]
    frame["hours_before"] = (early.dt.total_seconds() / 3600).round(2)
    frame["covered"] = early <= WINDOW
    return frame.sort_values(["kickoff", *match])[columns].reset_index(drop=True)


def utc_now() -> datetime:
    return datetime.now(UTC)
