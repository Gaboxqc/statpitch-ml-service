"""Fetch the current season's results, closing odds, cups and xG.

This is the step that lets the model learn. Everything downstream was automated
already: a monthly retrain, a promotion gate, weekly predictions. Nothing fetched
the results they were all waiting for.

Each source fails on its own. football-data.co.uk is required, because without
league results there is nothing to refresh. The cups (ESPN and openfootball) and
Understat's xG improve the features and are reported when missing, not fatal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from statpitch.data import espn, football_data, openfootball, store, understat
from statpitch.data.http import FetchError

log = logging.getLogger(__name__)

#: Months a new season's files may not exist yet, when the previous one still runs.
SEASON_START_MONTH = 7


@dataclass
class RefreshReport:
    season: int
    added: dict[str, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    latest_result: str | None = None


def current_season(today: pd.Timestamp | None = None) -> int:
    today = today or pd.Timestamp.today()
    return today.year if today.month >= SEASON_START_MONTH else today.year - 1


def refresh(season: int | None = None) -> RefreshReport:
    """Update every season file. Raises only when league results cannot be had."""
    season = current_season() if season is None else season
    report = RefreshReport(season=season)

    files = football_data.download_all(first_season=season, last_season=season, force=True)
    matches, odds = football_data.build(files)
    if matches.empty:
        raise football_data.IngestError(
            f"football-data.co.uk returned no {season}/{season + 1} results"
        )
    report.added["matches"] = store.write_season("matches", matches)
    report.latest_result = str(matches["date"].max().date())
    if not odds.empty:
        report.added["closing_odds"] = store.write_season("closing_odds", odds)

    for table, step in (("cups", _refresh_cups), ("match_xg", _refresh_xg)):
        try:
            report.added[table] = step(season, report)
        except Exception as exc:
            log.exception("refresh: %s failed", table)
            report.problems.append(f"{table} not refreshed: {exc}")
    return report


def _refresh_cups(season: int, report: RefreshReport) -> int:
    fetched: dict[str, pd.DataFrame] = {}
    frame = openfootball.build_all([season])
    if frame.empty:
        report.problems.append(f"cups: openfootball has no files for {season}")
    else:
        # A schedule lists matches still to come; only results belong in the log.
        played = frame[frame["home_goals"].notna() & frame["away_goals"].notna()]
        fetched = {str(c): rows for c, rows in played.groupby("competition_id")}
    fetched.update(_espn_results(season, report))

    held = store.load("cups")
    if not held.empty:
        # One competition that can't be read must not hold back the others.
        for competition_id, rows in held[held["season_start_year"] == season].groupby(
            "competition_id"
        ):
            new = fetched.get(str(competition_id), pd.DataFrame())
            if len(new) < len(rows):
                report.problems.append(
                    f"cups: {competition_id} has {len(new)} results, fewer than the "
                    f"{len(rows)} we hold; keeping ours"
                )
                fetched[str(competition_id)] = rows
    frames = [rows for rows in fetched.values() if not rows.empty]
    if not frames:
        raise RuntimeError(f"no cup results for {season}")
    return store.write_season("cups", pd.concat(frames, ignore_index=True))


def _espn_results(season: int, report: RefreshReport) -> dict[str, pd.DataFrame]:
    """This season's results of the cups ESPN supplies. Failures are reported."""
    first = pd.Timestamp(season, SEASON_START_MONTH, 1)
    last = min(pd.Timestamp.now(tz="UTC").tz_localize(None), first + pd.DateOffset(months=11))
    session, clubs = espn.new_session(), espn.Clubs()
    fetched = {}
    for competition_id in espn.LEAGUES:
        try:
            reading = espn.read(competition_id, first, last, session=session, clubs=clubs)
        except (FetchError, espn.EspnError) as exc:
            report.problems.append(f"cups: {competition_id} not read from ESPN: {exc}")
            continue
        report.problems.extend(f"cups: left out: {reason}" for reason in reading.left_out)
        fetched[competition_id] = reading.played
    return fetched


def _refresh_xg(season: int, report: RefreshReport) -> int:
    fetched = understat.fetch_all(first_season=season, last_season=season)
    if fetched.empty:
        raise understat.UnderstatError(f"no xG for {season}")
    # The club map is voted on by fixture identity, so it needs the full history:
    # three weeks of a new season cannot corroborate a promoted club's name.
    history = store.combine(store.load("understat"), fetched)
    matches = store.load("matches")
    names, _ = understat.derive_name_map(history, matches)
    joined = understat.attach_to_matches(fetched, matches, name_map=names)
    store.write_season("understat", fetched, key="understat_id")
    return store.write_season("match_xg", joined)
