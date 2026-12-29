"""Predictions saved before kickoff, to be scored after the match (R2).

`predictions.parquet` is replaced whole at every update, also after a match has
started, so it can't show what was predicted beforehand. Here each prediction is
one line in a monthly file, and lines are only ever added. The commit that adds a
line shows when it was made; `scripts/check_append_only.py` shows that it hasn't
changed since.

The `kickoff` in `fixtures.parquet` is never used. For a league it is local time
until an odds feed corrects it, so it can be two hours late, and a prediction made
during the match would pass. League kickoffs come from The Odds API's match list,
which is in UTC, and cup kickoffs from ESPN's `kickoff_utc`.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from statpitch import paths
from statpitch.data import football_data_live as live
from statpitch.data import odds_api

log = logging.getLogger(__name__)

#: Matches further away are saved by a later run. A week gives each match several
#: chances when a run fails, and provisional dates move by a few days.
WINDOW = timedelta(days=7)

#: Nothing is saved this close to kickoff, so that the commit also reaches GitHub
#: before the match starts.
MARGIN = timedelta(minutes=15)

#: Enough to score with, and coarse enough that floating-point noise between two
#: runs doesn't count as a new prediction.
DECIMALS = 6

_PROBABILITIES = ("prob_home", "prob_draw", "prob_away")


class LatePrediction(ValueError):
    """The match has started, or is about to."""


def month_file(when: datetime, directory: Path | None = None) -> Path:
    return (directory or paths.saved_predictions_dir()) / f"{when:%Y-%m}.jsonl"


def load(directory: Path | None = None) -> list[dict]:
    """Every saved prediction, oldest first."""
    records: list[dict] = []
    for path in sorted((directory or paths.saved_predictions_dir()).glob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            records.extend(json.loads(line) for line in lines if line.strip())
    return records


def _instant(stamp: str) -> datetime:
    parsed = datetime.fromisoformat(stamp)
    if parsed.tzinfo is None:
        raise ValueError(f"{stamp} has no time zone")
    return parsed.astimezone(UTC)


def _stamp(when: datetime) -> str:
    return when.astimezone(UTC).isoformat(timespec="seconds")


def kickoffs(events: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, datetime]:
    """fixture_id -> kickoff, for `odds_api.parse_events` rows we recognise.

    Both clubs must match one listed fixture. A name that isn't recognised leaves
    that kickoff unknown; it is never guessed.
    """
    if events.empty:
        return {}
    named = events.rename(columns={"home_team": "fd_home", "away_team": "fd_away"})
    clubs = {c: r.mapping for c, r in live.resolve_all(named, predictions).items()}
    listed = {
        (row.competition_id, row.home_team, row.away_team): str(row.fixture_id)
        for row in predictions.itertuples()
    }
    found = {}
    for row in named.itertuples():
        mapping = clubs[str(row.competition_id)]
        fixture_id = listed.get(
            (row.competition_id, mapping.get(row.fd_home), mapping.get(row.fd_away))
        )
        if fixture_id is not None:
            starts = pd.Timestamp(f"{row.date:%Y-%m-%d} {row.kickoff}", tz="UTC")
            found[fixture_id] = starts.to_pydatetime()
    return found


def listed_kickoffs(fixtures: pd.DataFrame) -> dict[str, datetime]:
    """fixture_id -> kickoff, for the matches whose list gives an exact one."""
    if "kickoff_utc" not in fixtures.columns:
        return {}
    timed = fixtures[fixtures["kickoff_utc"].notna()]
    return {
        str(fixture_id): _instant(stamp)
        for fixture_id, stamp in zip(timed["fixture_id"], timed["kickoff_utc"], strict=True)
    }


def to_records(
    predictions: pd.DataFrame,
    starts: Mapping[str, datetime],
    saved: Iterable[dict],
    now: datetime,
) -> list[dict]:
    """The predictions to add now: not started, within a week, and changed."""
    latest = {str(r["fixture_id"]): r for r in saved}
    records = []
    for row in predictions.to_dict("records"):
        fixture_id = str(row["fixture_id"])
        previous = latest.get(fixture_id)
        kickoff = starts.get(fixture_id)
        if kickoff is None and previous and previous["kickoff_utc"]:
            # Started matches leave the list, and the list can be down. What we
            # last knew is still the best answer to "has it started?".
            kickoff = _instant(previous["kickoff_utc"])

        if kickoff is not None:
            if not now + MARGIN < kickoff <= now + WINDOW:
                continue
        else:
            # Without a time, "today" could mean an hour ago.
            day = pd.Timestamp(row["date"]).date()
            if not now.date() < day <= (now + WINDOW).date():
                continue

        record = {
            "fixture_id": fixture_id,
            "competition_id": str(row["competition_id"]),
            "kickoff_utc": None if kickoff is None else _stamp(kickoff),
            "saved_at": _stamp(now),
            "model_version": str(row["model_version"]),
            **{name: round(float(row[name]), DECIMALS) for name in _PROBABILITIES},
        }
        if previous and all(
            previous[key] == value for key, value in record.items() if key != "saved_at"
        ):
            continue
        records.append(record)
    return records


def _check(record: dict) -> None:
    saved_at = _instant(record["saved_at"])
    if record["kickoff_utc"] and _instant(record["kickoff_utc"]) <= saved_at + MARGIN:
        raise LatePrediction(
            f"{record['fixture_id']} kicks off at {record['kickoff_utc']}, too late "
            f"for a prediction saved at {record['saved_at']}"
        )
    values = [record[name] for name in _PROBABILITIES]
    # `not (a and b)` so that a missing number, which fails every comparison, is caught.
    if not (all(0 <= v <= 1 for v in values) and math.isclose(sum(values), 1, abs_tol=1e-4)):
        raise ValueError(f"{record['fixture_id']}: {values} are not probabilities")


def append(records: list[dict], now: datetime, directory: Path | None = None) -> Path:
    """Add lines to the month's file. One bad record and nothing is written."""
    for record in records:
        _check(record)
    path = month_file(now, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def counted(records: Iterable[dict], kickoff: datetime | None = None) -> dict | None:
    """The one prediction of a match that is scored: the last before kickoff.

    `records` are one match's. `kickoff` is the time published with the result,
    which also covers a match that was moved after its prediction was saved.
    Without it, the newest saved kickoff is used; without either, nothing counts.
    """
    ordered = sorted(records, key=lambda r: _instant(r["saved_at"]))
    if len({r["fixture_id"] for r in ordered}) > 1:
        raise ValueError("these predictions belong to more than one match")
    if kickoff is None:
        known = [r["kickoff_utc"] for r in ordered if r["kickoff_utc"]]
        if not known:
            return None
        kickoff = _instant(known[-1])
    elif kickoff.tzinfo is None:
        raise ValueError("the kickoff needs a time zone; our sources mix local time and UTC")
    before = [r for r in ordered if _instant(r["saved_at"]) < kickoff]
    return before[-1] if before else None


def fetch_events(competition_ids: Iterable[str]) -> tuple[pd.DataFrame, list[str]]:
    """Upcoming matches with their UTC kickoffs, and the competitions that failed.

    Costs no credits.
    """
    frames, failed = [], []
    budget = odds_api.Budget()
    for competition_id in competition_ids:
        # Never cached: a kickoff can move on the day.
        payload = odds_api.fetch_events(competition_id, budget=budget, max_age=0)
        if payload is None:
            failed.append(competition_id)
            continue
        frame = odds_api.parse_events(payload, competition_id)
        if not frame.empty:
            frames.append(frame)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), failed


def utc_now() -> datetime:
    return datetime.now(UTC)
