"""Why the model favours one club over the other, per match (R6, decision 008).

Why the reasons don't come from `explain`
=========================================

`explain` lists what moved each club's goal rate. Its linear half measures from
zero, not from an average club, so "goals rating raises goals" heads the list for
most clubs, weak ones included. As a sentence that is wrong.

It also splits the ratings in a way that has no plain meaning. The linear half reads
"goals rating" and "how far the odds rating departs from it", so its odds contribution
can favour the club that bookmakers rate lower. `_linear_by_signal` puts the two back
into what each source says by itself.

A reader asks something else: why this club rather than that one? So a reason here is
a difference between the two clubs, in log goal rate, minus what the same difference
is in a typical match of the competition. In a league every club plays at home as often
as away, so that typical part is what the home club gains from being at home. The pieces
add up exactly:

    log(home goals / away goals) = home advantage + the reasons, small ones included
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from statpitch import taxonomy
from statpitch.models import european, explain, rating_glm
from statpitch.models.goals import LINEAR_WEIGHT, GoalModel
from statpitch.models.match_facts import HOME_ADVANTAGE, OTHER, WORDS

#: Seasons that say what is typical of a competition.
TYPICAL_SEASONS = 2


def signal_of(column: str) -> str:
    """Which signal an input of the goal model or the European model belongs to."""
    if "price" in column:
        return "odds"
    if "sot" in column:
        return "shots"
    if "xg" in column:
        return "xg"
    if "elo" in column:
        return "elo"
    if "rest" in column or "congestion" in column or "matches_14d" in column:
        return "rest"
    if "goals" in column or "venue_scored" in column or "venue_conceded" in column:
        return "goals"
    return OTHER


def differences(model: GoalModel, rows: pd.DataFrame) -> pd.DataFrame:
    """Per match and signal, the home side's contributions minus the away side's.

    `HOME_ADVANTAGE` is what is left of log(home goals / away goals): the part that
    doesn't depend on who plays.
    """
    by_signal = {}
    for side in explain.SIDES:
        by_signal[side] = _by_signal(
            explain.shap_values(model, rows, side),
            explain.contribution_columns(model, side),
        )
        if model.linear is not None:
            by_signal[side] += _linear_by_signal(model.linear, rows, side)
    home, away = model.predict(rows)
    return _with_remainder(by_signal["home"], by_signal["away"], home, away)


def european_differences(
    model: european.EuropeanModel, rows: pd.DataFrame
) -> pd.DataFrame:
    """The same for the European model, whose inputs are already home minus away."""
    by_signal = {
        side: _by_signal(
            model.contributions(rows, side).to_numpy(dtype=float),
            list(european.INPUTS.values()),
        )
        for side in european.SIDES
    }
    home, away = model.predict(rows)
    return _with_remainder(by_signal["home"], by_signal["away"], home, away)


def _by_signal(values: np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=range(len(values)), columns=[*WORDS, OTHER])
    for position, column in enumerate(columns):
        out[signal_of(column)] += values[:, position]
    return out


def _linear_by_signal(
    linear: rating_glm.RatingGLM, rows: pd.DataFrame, side: str
) -> pd.DataFrame:
    """What to move between the signals so that each stands for its own rating.

    The linear half multiplies a coefficient by log(odds rate) - log(goals rate), and
    the same for shots and xG. The first part is what the odds say; the second belongs
    to the goals record. The rows sum to zero, so the prediction stays the same.
    """
    out = pd.DataFrame(0.0, index=range(len(rows)), columns=[*WORDS, OTHER])
    inputs = rating_glm.design(rows, side).reset_index(drop=True)
    coefficients = linear.coefficients[side]
    for source, signal in (("price", "odds"), ("sot", "shots"), ("xg", "xg")):
        measured = 1.0 - inputs[f"{source}_missing"]
        for club in ("own", "other"):
            weight = LINEAR_WEIGHT * coefficients[f"{source}_{club}"]
            moved = weight * inputs[f"goals_{club}"] * measured
            out[signal] += moved
            out["goals"] -= moved
    return out


def _with_remainder(
    home: pd.DataFrame, away: pd.DataFrame, home_goals: np.ndarray, away_goals: np.ndarray
) -> pd.DataFrame:
    out = home - away
    out[HOME_ADVANTAGE] = np.log(home_goals) - np.log(away_goals) - out.sum(axis=1)
    return out


def typical_differences(model: GoalModel, history: pd.DataFrame) -> pd.DataFrame:
    """The average difference per signal in each league's recent matches.

    The home club usually has the better numbers because it is at home, not because
    it is better. That part belongs to home advantage.

    Leagues only. In a domestic cup the smaller club is often the home side, so its
    average says who was drawn at home and not what playing there is worth.
    """
    leagues = [c.competition_id for c in taxonomy.registry().of_type("league")]
    rows = _recent(history[history["competition_id"].isin(leagues)])
    return differences(model, rows).groupby(rows["competition_id"]).mean()


def typical_european_differences(
    model: european.EuropeanModel, history: pd.DataFrame
) -> pd.DataFrame:
    """The same for the European cups, from the rounds played as a table."""
    rows = _recent(history[history["table_phase"].astype(bool)])
    return european_differences(model, rows).groupby(rows["competition_id"]).mean()


def _recent(history: pd.DataFrame) -> pd.DataFrame:
    seasons = history.groupby("competition_id")["season"].transform(
        lambda s: s.isin(sorted(s.unique())[-TYPICAL_SEASONS:])
    )
    return history[seasons.astype(bool)].reset_index(drop=True)


def centre(
    differences: pd.DataFrame, competitions: pd.Series, typical: pd.DataFrame
) -> pd.DataFrame:
    """Move the typical difference from the signals to home advantage.

    A competition without a typical difference of its own, such as a domestic cup, gets
    the average of those that have one.
    """
    usual = typical.reindex(competitions.to_numpy()).fillna(typical.mean())
    usual = usual.reset_index(drop=True)
    signals = [c for c in differences.columns if c != HOME_ADVANTAGE]
    out = differences.reset_index(drop=True).copy()
    out[signals] -= usual[signals]
    out[HOME_ADVANTAGE] += usual[signals].sum(axis=1)
    return out
