"""Fetch the current season's results, closing odds, cups and xG.

This is the step that lets the model learn. Everything downstream was automated
already: a monthly retrain, a promotion gate, weekly predictions. Nothing fetched
the results they were all waiting for.

Each source fails on its own. football-data.co.uk is required, because without
league results there is nothing to refresh. openfootball's cups and Understat's xG
improve the features and are reported when missing, not fatal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from statpitch.data import football_data, openfootball, store, understat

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
            report.added[table] = step(season)
        except Exception as exc:
            log.exception("refresh: %s failed", table)
            report.problems.append(f"{table} not refreshed: {exc}")
    return report


def _refresh_cups(season: int) -> int:
    frame = openfootball.build_all([season])
    if frame.empty:
        raise openfootball.OpenFootballError(f"no cup files for {season}")
    # A schedule lists matches still to come; only results belong in the log.
    played = frame[frame["home_goals"].notna() & frame["away_goals"].notna()]
    return store.write_season("cups", played.reset_index(drop=True))


def _refresh_xg(season: int) -> int:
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
