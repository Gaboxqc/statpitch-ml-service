"""Club Elo ratings that moved further in one step than a real update can.

Apart from `club_elo` because the API needs it too, and that module brings the
download libraries the API is deployed without.
"""

from __future__ import annotations

import pandas as pd

#: No club gains or loses this many points in one real update. Shakhtar lost 327 on
#: 2026-07-03 without playing. Of the ratings since 2010, only Perugia's in 2014 and
#: Rangers' in 2016 did the same, each on changing division.
MAX_STEP = 250.0

#: How long a rating stays suspect after such a step.
STEP_MEMORY = pd.Timedelta(days=365)


def broken_steps(table: pd.DataFrame) -> dict[str, list[pd.Timestamp]]:
    """clubelo_name -> the dates on which its rating moved impossibly far."""
    table = table.assign(valid_from=pd.to_datetime(table["valid_from"]))
    ordered = table.drop_duplicates(["clubelo_name", "valid_from"]).sort_values(
        ["clubelo_name", "valid_from"]
    )
    steps = ordered.groupby("clubelo_name")["elo"].diff().abs()
    broken = ordered[steps > MAX_STEP]
    return {
        str(club): list(group["valid_from"])
        for club, group in broken.groupby("clubelo_name")
    }


def is_broken(steps: dict[str, list[pd.Timestamp]], club: str, on: pd.Timestamp) -> bool:
    """Whether the rating in force on this date follows a recent impossible step."""
    return any(on - STEP_MEMORY <= step < on for step in steps.get(club, []))
