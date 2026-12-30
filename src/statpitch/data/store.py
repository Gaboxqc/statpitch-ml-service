"""The match, odds, cup and xG tables, as every consumer should read them.

Each table is an archive and season files. The **archive** (`matches_clean.parquet`
and friends) is the bulk ingest, large and rarely rewritten. The **season files**
hold one season each, such as `processed/season/2026/` for 2026/27. The scheduled
`refresh_results` job rewrites the current season's and leaves the others alone.

They are separate because of repository size. The archive's odds table is 7 MB,
and committing it after every matchday would add hundreds of megabytes a year to
record a few hundred rows. Not committing it was worse: results stopped on
2026-09-03 and four monthly retrains ran on byte-identical inputs.

Until December 2026 there was one season file for whichever season was current.
The first results of a new season would have replaced the whole previous one.

A season file wins wherever it and the archive describe a (competition, season).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from statpitch import paths

log = logging.getLogger(__name__)

#: table -> archive file name. Season files have the same name, in a folder per season.
TABLES = {
    "matches": "matches_clean.parquet",
    "closing_odds": "closing_odds.parquet",
    "cups": "cup_matches.parquet",
    "understat": "understat_xg.parquet",
    "match_xg": "match_xg.parquet",
}


def archive_file(table: str) -> Path:
    return paths.processed_dir() / TABLES[table]


def season_file(table: str, season: int) -> Path:
    """Where one season's rows live. 2026 is season 2026/27."""
    return paths.processed_dir() / "season" / str(season) / TABLES[table]


def season_files(table: str) -> list[Path]:
    """Every season file of a table, oldest season first."""
    return sorted((paths.processed_dir() / "season").glob(f"[0-9]*/{TABLES[table]}"))


def load(table: str) -> pd.DataFrame:
    """One table, archive and season files combined. Empty if there are none."""
    archive = archive_file(table)
    seasons = [f for f in map(pd.read_parquet, season_files(table)) if not f.empty]
    if not seasons:
        return pd.read_parquet(archive) if archive.exists() else pd.DataFrame()
    current = pd.concat(seasons, ignore_index=True)
    return combine(pd.read_parquet(archive), current) if archive.exists() else current


def combine(archive: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Archive rows, minus every (competition, season) a season file restates."""
    keys = _season_keys(archive), _season_keys(current)
    kept = archive[~keys[0].isin(set(keys[1]))]
    return pd.concat([kept, current], ignore_index=True)


def _season_keys(frame: pd.DataFrame) -> pd.Series:
    if "season" in frame.columns:
        return frame["competition_id"].astype(str) + "|" + frame["season"].astype(str)
    if "season_start_year" in frame.columns:
        return frame["competition_id"].astype(str) + "|" + frame["season_start_year"].astype(str)
    # match_xg carries only a match_id, which is unique, so it is its own key.
    return frame["match_id"].astype(str)


class ShrinkageError(RuntimeError):
    """A refresh returned less than is already held."""


def write_season(
    table: str, frame: pd.DataFrame, season: int, *, key: str = "match_id"
) -> int:
    """Replace this season's file, returning how many rows are new.

    Refuses to shrink a competition. A results file only grows, so a smaller one
    is a truncated download or a soft-404, and overwriting with it would delete
    matches from every rating and form window without an error anywhere.
    """
    path = season_file(table, season)
    before: set[str] = set()
    held = load(table)
    if not held.empty and key in held.columns:
        before = set(held[key].astype(str))
        column = "season" if "season" in frame.columns else "season_start_year"
        if {"competition_id", column} <= set(held.columns) & set(frame.columns):
            current = held[held[column].isin(set(frame[column]))]
            old = current.groupby("competition_id")[key].nunique()
            new = frame.groupby("competition_id")[key].nunique()
            shrunk = {c: (int(n), int(new.get(c, 0))) for c, n in old.items() if new.get(c, 0) < n}
            if shrunk:
                raise ShrinkageError(
                    f"{table}: refusing to replace a season with fewer rows "
                    f"(held, fetched): {shrunk}"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    added = len(set(frame[key].astype(str)) - before)
    log.info("store: %s %d season file now %d rows, %d new", table, season, len(frame), added)
    return added
