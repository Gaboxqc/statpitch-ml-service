"""Fetch the current season's results, closing odds, cups and xG.

This is the step that lets the model learn. Everything downstream was automated
already: a monthly retrain, a promotion gate, weekly predictions. Nothing fetched
the results they were all waiting for.

Each source fails on its own. football-data.co.uk is required, because without
league results there is nothing to refresh, except before a season's first match.
The cups (ESPN and openfootball) and the xG in the league files improve the
features and are reported when missing, not fatal.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from statpitch import taxonomy
from statpitch.data import espn, football_data, openfootball, store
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
    """Update this season's files. Raises only when league results cannot be had."""
    season = current_season() if season is None else season
    report = RefreshReport(season=season)

    files = football_data.download_all(first_season=season, last_season=season, force=True)
    matches, odds = football_data.build(files)
    if not files and _not_started(season):
        # The site says that no league has a file yet, which is so from 1 July to the
        # first weekend of August. Failing would also stop the daily predictions.
        report.problems.append(f"no league has {season}/{season + 1} results yet")
        report.latest_result = str(store.load("matches")["date"].max().date())
        _run({"cups": lambda: _refresh_cups(season, report)}, report)
        return report
    if matches.empty:
        raise football_data.IngestError(
            f"football-data.co.uk returned no {season}/{season + 1} results"
        )
    report.added["matches"] = store.write_season("matches", matches, season)
    report.latest_result = str(matches["date"].max().date())
    if not odds.empty:
        report.added["closing_odds"] = store.write_season("closing_odds", odds, season)

    _run({
        "cups": lambda: _refresh_cups(season, report),
        "match_xg": lambda: _refresh_xg(files, matches, season),
    }, report)
    return report


def _not_started(season: int) -> bool:
    """Do we hold last season's league results and none of this season's?

    Once a season has results, a site without files is broken. If they never come,
    the health check notices, because ESPN has the matches (`ops.health`).
    """
    held = store.load("matches")
    if held.empty:
        return False
    seasons = set(held["season"])
    label = football_data.season_label
    return label(season - 1) in seasons and label(season) not in seasons


def _run(steps: dict[str, Callable[[], int]], report: RefreshReport) -> None:
    """The steps that may fail without costing the others."""
    for table, step in steps.items():
        try:
            report.added[table] = step()
        except Exception as exc:
            log.exception("refresh: %s failed", table)
            report.problems.append(f"{table} not refreshed: {exc}")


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
    return store.write_season("cups", pd.concat(frames, ignore_index=True), season)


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


def _refresh_xg(
    files: list[football_data.SeasonFile], matches: pd.DataFrame, season: int
) -> int:
    """This season's xG, from the files the results came from.

    Up to 2025/26 it is Understat's, which went offline in November 2026. Only the
    leagues Understat covered are read. The files have xG for the other three as
    well, but the model never learned what to do with it there.
    """
    learned = {c.competition_id for c in taxonomy.registry() if c.understat_code}
    xg = football_data.expected_goals(
        [f for f in files if f.competition_id in learned], matches
    )
    if xg.empty:
        raise football_data.IngestError("the league files have no xG")
    return store.write_season("match_xg", xg, season)
