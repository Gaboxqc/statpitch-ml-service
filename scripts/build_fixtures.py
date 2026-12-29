"""Build the upcoming-fixtures artifact (Roadmap §7).

    python scripts/build_fixtures.py [--seasons 2026 2027] [--horizon-days 120]

Serving cannot fetch this itself. NFR-2 forbids a network call on a request
path, and `serving/app.py` loads its artifacts once at startup precisely so a
prediction is never the thing that pays for a download. So the fixture list is
built here, offline, and committed as a parquet the way every other processed
artifact is.

**This artifact goes stale, and that is visible rather than silent.** A fixture
list is a claim about the future, and kickoff times move. `generated_at` is
written into the file and reported by `/fixtures/upcoming`, so a consumer can see
how old the answer is instead of inferring freshness from the fact that a
response arrived. Roadmap §11 puts the rebuild on the weekly schedule alongside
the retrain; until then this is run by hand.

The Champions League, the Europa League and the DFB-Pokal come from ESPN, and
only from ESPN (decision 006). When it can't be read, the matches we already had
stay on the list. An empty cup is normal, not a failure: its next round may not be
drawn yet.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from statpitch import paths, taxonomy
from statpitch.data import espn, odds_api
from statpitch.data import openfootball as of
from statpitch.data.http import FetchError, PoliteSession
from statpitch.data.identity import ClubIndex
from statpitch.env import load_dotenv

log = logging.getLogger("build_fixtures")

#: How far ahead to keep. A full season of fixtures is published at once, and
#: serving the lot would hand a consumer 380 rows per league of which the far end
#: is the least reliable — kickoff times beyond a few months are provisional.
DEFAULT_HORIZON_DAYS = 120

#: How far BACK to keep fixtures, and why this is not zero.
#:
#: A provisional date is a nominal matchday date, and the real kickoffs spread
#: around it — La Liga matchday 1 2026/27 sat on Sunday 16 August and was played
#: from the 14th to the 17th. Filtering to `date >= today` therefore drops
#: fixtures that have not been played yet, because their *placeholder* is in the
#: past while their *actual* kickoff is ahead. That is exactly what happened: the
#: whole of matchday 1 vanished from the artifact on the 17th, and /today
#: returned nothing on a day with real matches.
#:
#: Wider than `collect_fixtures.MAX_DATE_SHIFT_DAYS` (3), so any fixture the
#: correction could still move forward survives long enough to be corrected.
#: Genuinely past fixtures are hidden at request time instead, where
#: /fixtures/upcoming defaults `from` to today.
LOOKBACK_DAYS = 5


#: Fixture sources, best first. Ties are broken here rather than by row count,
#: because "which source has more rows" is a coin toss that changes weekly.
#:
#: ESPN and openfootball win over the Odds API on the two things a fixture
#: is consumed for: they publish a round label, which `taxonomy.resolve_format`
#: needs and the Odds API cannot supply (its rows carry
#: `stage_confirmed=false`), and they write formal club names, which is the
#: spelling `map_fixture_clubs` already has aliases for.
SOURCE_PRIORITY = ("espn", "openfootball", "odds_api")


def _one_source_per_competition(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the highest-priority source that actually covers each competition."""
    rank = {name: i for i, name in enumerate(SOURCE_PRIORITY)}
    keep = []
    for competition_id, rows in frame.groupby("competition_id", sort=False):
        sources = set(rows["source"])
        best = min(sources, key=lambda s: rank.get(s, len(rank)))
        if len(sources) > 1:
            log.warning(
                "%s: covered by %s; keeping %s and dropping %d row(s) from the "
                "rest, which describe the same fixtures under other club names",
                competition_id, ", ".join(sorted(sources)), best,
                int((rows["source"] != best).sum()),
            )
        keep.append(rows[rows["source"] == best])
    return pd.concat(keep, ignore_index=True)


def _espn_cups(previous: pd.DataFrame, today: date, first: date, last: date) -> pd.DataFrame:
    """The cup matches ESPN lists, plus those it should have listed and didn't.

    A failed or shortened reply must not take a published match off the site.
    """
    session, clubs = espn.new_session(), espn.Clubs()
    held = previous[previous["source"] == "espn"] if not previous.empty else previous
    frames = []
    for competition_id in espn.LEAGUES:
        before = held[held["competition_id"] == competition_id] if not held.empty else held
        try:
            reading = espn.read(competition_id, first, last, session=session, clubs=clubs)
        except (FetchError, espn.EspnError) as exc:
            log.error("%s: ESPN not read (%s); keeping the %d match(es) we had",
                      competition_id, exc, len(before))
            frames.append(before)
            continue
        for reason in reading.left_out:
            log.warning("left out: %s", reason)
        if not before.empty:
            missing = before[
                ~before["api_event_id"].isin(reading.seen)
                & (before["date"] >= pd.Timestamp(today))
                & (before["date"] <= pd.Timestamp(last))
            ]
            if not reading.scheduled.empty:
                # The same tie under a new id is not missing.
                missing = missing[~missing["fixture_id"].isin(reading.scheduled["fixture_id"])]
            if not missing.empty:
                log.warning("%s: no longer in ESPN's list, kept as it was: %s",
                            competition_id, ", ".join(missing["fixture_id"]))
                frames.append(missing)
        frames.append(reading.scheduled)
    frames = [frame for frame in frames if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _use_league_names(
    cups: pd.DataFrame, listed: pd.DataFrame, previous: pd.DataFrame, index: ClubIndex
) -> pd.DataFrame:
    """Show a club under the name its league's matches already use.

    The site would otherwise treat "Manchester City" and "Manchester City FC" as
    two clubs. If the league's list is missing today, last time's name stays.
    """
    names = {
        index.canonical(name): name
        for row in listed.itertuples()
        if taxonomy.get(row.competition_id).competition_type == "league"
        for name in (row.home_team, row.away_team)
    }
    before = {}
    if not previous.empty:
        before = previous.drop_duplicates("fixture_id").set_index("fixture_id")
        before = before[["home_team", "away_team"]].to_dict("index")

    out = cups.copy()
    for side in ("home_team", "away_team"):
        out[side] = [
            names.get(index.canonical(name)) or before.get(fixture_id, {}).get(side) or name
            for fixture_id, name in zip(cups["fixture_id"], cups[side], strict=True)
        ]
    return out


def build(
    seasons: list[int],
    horizon_days: int,
    lookback_days: int = LOOKBACK_DAYS,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The upcoming matches of every source. `previous` is the list this replaces."""
    previous = pd.DataFrame() if previous is None else previous
    now = datetime.now(UTC).date()
    session = PoliteSession()
    sources = [of.build_all_schedules(seasons, session=session)]

    # The four national cups nothing free can reach, and Turkey. Costs no credits
    # — the Odds API's /events endpoint is free and only /odds is metered — but it
    # needs a key, and without one this returns nothing and says which competitions
    # that leaves uncovered.
    sources.append(odds_api.build_all_schedules(session=session))

    cups = _espn_cups(
        previous, now, now - timedelta(days=lookback_days), now + timedelta(days=horizon_days)
    )
    if not cups.empty:
        others = [f for f in sources if not f.empty]
        # Only the source each league is kept from. A league can come from two, and
        # the dropped one's names ("Fenerbahce", "Fenerbahçe") aren't on the site.
        listed = (
            _one_source_per_competition(pd.concat(others, ignore_index=True))
            if others else pd.DataFrame()
        )
        sources.append(_use_league_names(cups, listed, previous, ClubIndex.load()))

    populated = [f for f in sources if not f.empty]
    if not populated:
        return pd.DataFrame()
    frame = pd.concat(populated, ignore_index=True)

    # A fixture published by two sources keeps the row with a confirmed kickoff.
    frame = (
        frame.sort_values(["fixture_id", "date_confirmed"])
        .drop_duplicates(subset="fixture_id", keep="last")
    )

    # ...but that only collapses an overlap the two sources agree on spelling.
    # They do not: `fixture_id` is built from club names, and The Odds API writes
    # "Galatasaray" where openfootball writes "Galatasaray SK". Two sources
    # covering one competition therefore produce two DISJOINT id sets and the
    # drop above passes both through, double-listing every fixture in it.
    #
    # This became reachable when TUR.SUPERLIG was added: openfootball has not
    # published its 2026-27 file, so Turkey is served from the Odds API, and the
    # day openfootball publishes it the league would silently double. Collapsing
    # per competition instead of per fixture is what makes that a non-event.
    frame = _one_source_per_competition(frame)

    today = pd.Timestamp(now)
    floor = today - pd.Timedelta(days=lookback_days)
    horizon = today + pd.Timedelta(days=horizon_days)
    upcoming = frame[(frame["date"] >= floor) & (frame["date"] <= horizon)]
    return upcoming.sort_values(["date", "competition_id"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seasons", type=int, nargs="+", default=None,
        help="Season start years. Defaults to the current and next season.",
    )
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Before anything asks whether a credential is configured. `.env.example`
    # has always told people to put one here; nothing read it until now.
    load_dotenv()

    if args.seasons is None:
        # A season is named for the year it starts, and starts in July.
        now = datetime.now(UTC)
        current = now.year if now.month >= 7 else now.year - 1
        args.seasons = [current, current + 1]

    destination = paths.fixtures_file()
    previous = pd.read_parquet(destination) if destination.exists() else None
    frame = build(args.seasons, args.horizon_days, args.lookback_days, previous)
    if frame.empty:
        log.error("no fixtures found for seasons %s — artifact not written", args.seasons)
        return 1

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    frame = frame.copy()
    frame["generated_at"] = generated_at

    paths.ensure_dirs()
    frame.to_parquet(destination, index=False)

    by_competition = frame.groupby("competition_id").size().sort_values(ascending=False)
    log.info(
        "wrote %d fixtures to %s (%s .. %s)",
        len(frame), destination,
        frame["date"].min().date(), frame["date"].max().date(),
    )
    log.info("by competition: %s", json.dumps(by_competition.to_dict()))

    log.info("by source: %s", json.dumps(frame.groupby("source").size().to_dict()))

    missing = sorted((set(of.SCHEDULE_SOURCES) | set(espn.LEAGUES)) - set(by_competition.index))
    if missing:
        # Two different absences, and conflating them is how a dead upstream
        # source hides for a fortnight. A cup with no published draw genuinely
        # has nothing to publish; a cup with no source at all will never publish
        # anything, however long you wait.
        sourced = set(of.SCHEDULE_SOURCES) | set(espn.LEAGUES)
        undrawn = [c for c in missing if c in sourced]
        unsourced = [c for c in missing if c not in sourced]
        if undrawn:
            log.info("no fixtures published yet for: %s", ", ".join(undrawn))
        if unsourced:
            log.warning(
                "no fixture source at all for: %s — these will stay empty until "
                "one is added, which is not the same as an undrawn round",
                ", ".join(unsourced),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
