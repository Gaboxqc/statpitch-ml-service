"""What a written explanation may say about one match (R6, decision 008).

Whoever writes the text, an AI model or a template, gets a `MatchFacts` and nothing
else. A fact that isn't here can't be in the text.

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

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from statpitch import taxonomy
from statpitch.models import european, explain, rating_glm
from statpitch.models.goals import LINEAR_WEIGHT, GoalModel

Side = Literal["home", "away"]
Favours = Literal["home", "away", "neither"]

HOME_ADVANTAGE = "home_advantage"
#: Inputs that fit no sentence. They count in the sum and are never named.
OTHER = "other"

#: What each signal is, in words a reader knows. A signal without words is never named.
WORDS: Mapping[str, str] = {
    HOME_ADVANTAGE: "playing at home",
    "goals": "goals scored and conceded in past matches",
    "odds": "bookmakers' closing odds in past matches",
    "shots": "shots on target in past matches",
    "xg": "expected goals (xG) in past matches",
    "elo": "Club Elo rating",
    "rest": "rest between matches",
}

#: A smaller reason moves the ratio of the two clubs' goals by less than 5%.
MIN_STRENGTH = 0.05
MAX_REASONS = 3

#: Home and away chances closer than this are "no clear favourite".
CLOSE = 0.05

#: "In the last 10 matches" is only true of a club with 10 matches on record.
LAST = 10

#: Seasons that say what is typical of a competition.
TYPICAL_SEASONS = 2

#: The kind of club, not which club. The website's `displayName` has the same list, and
#: the text stands beside its names.
_CLUB_NOISE = frozenset((
    "fc", "cf", "afc", "cfc", "sc", "ac", "cd", "rcd", "rc", "ud", "sd", "ss", "ssc",
    "as", "club", "calcio",
))


@dataclass(frozen=True, slots=True)
class Reason:
    signal: str
    favours: Side
    #: How much it moves log(home goals / away goals), without the sign.
    strength: float


@dataclass(frozen=True, slots=True)
class Form:
    """Average goals per match in a club's last `LAST` matches."""

    scored: float
    conceded: float


@dataclass(frozen=True, slots=True)
class MatchFacts:
    fixture_id: str
    competition: str
    home: str
    away: str
    #: Whole percentages, as a text would print them.
    home_win: int
    draw: int
    away_win: int
    favourite: Favours
    home_goals: float
    away_goals: float
    home_form: Form | None
    away_form: Form | None
    #: Strongest first.
    reasons: tuple[Reason, ...]

    def club(self, side: Side) -> str:
        return self.home if side == "home" else self.away


def short_name(name: str) -> str:
    """The club's name as the website prints it: `Arsenal FC` is `Arsenal`."""
    words = name.split()
    kept = list(words)
    while kept and _is_noise(kept[0]):
        kept.pop(0)
    while kept and _is_noise(kept[-1]):
        kept.pop()
    return " ".join(kept) if kept else name


def _is_noise(word: str) -> bool:
    return word.lower().replace(".", "").replace("'", "") in _CLUB_NOISE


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


def reasons(differences: Mapping[str, float]) -> tuple[Reason, ...]:
    """The strongest differences of one match, without the ones too small to matter."""
    found = [
        Reason(signal, "home" if value > 0 else "away", abs(value))
        for signal, value in differences.items()
        if signal in WORDS and math.isfinite(value) and abs(value) >= MIN_STRENGTH
    ]
    return tuple(sorted(found, key=lambda r: -r.strength)[:MAX_REASONS])


def _form(row: Mapping, side: Side) -> Form | None:
    played, scored, conceded = (
        math.nan if value is None else float(value)
        for value in (
            row.get(f"{side}_matches_played"),
            row.get(f"{side}_goals_for_{LAST}"),
            row.get(f"{side}_goals_against_{LAST}"),
        )
    )
    if math.isnan(scored) or math.isnan(conceded) or not played >= LAST:
        return None
    return Form(round(scored, 1), round(conceded, 1))


def match_facts(
    prediction: Mapping,
    row: Mapping,
    differences: Mapping[str, float],
    *,
    neutral_venue: bool,
) -> MatchFacts:
    """The facts of one match.

    `prediction` is a row of predictions.parquet, which has the names and numbers the
    website shows. `row` is the match's row of model inputs, and `differences` its row
    from `centre`. On a neutral ground nobody plays at home, whatever the model assumed.
    """
    if neutral_venue:
        differences = {k: v for k, v in differences.items() if k != HOME_ADVANTAGE}
    chances = {side: float(prediction[f"prob_{side}"]) for side in ("home", "draw", "away")}
    gap = chances["home"] - chances["away"]
    favourite: Favours = "neither"
    if abs(gap) >= CLOSE:
        favourite = "home" if gap > 0 else "away"
    full = {side: str(prediction[f"{side}_team"]) for side in ("home", "away")}
    names = {side: short_name(name) for side, name in full.items()}
    if names["home"] == names["away"]:
        names = full
    competition_id = str(prediction["competition_id"])
    return MatchFacts(
        fixture_id=str(prediction["fixture_id"]),
        competition=taxonomy.get(competition_id).name,
        home=names["home"],
        away=names["away"],
        home_win=round(100 * chances["home"]),
        draw=round(100 * chances["draw"]),
        away_win=round(100 * chances["away"]),
        favourite=favourite,
        home_goals=round(float(prediction["lambda_home"]), 1),
        away_goals=round(float(prediction["lambda_away"]), 1),
        home_form=_form(row, "home"),
        away_form=_form(row, "away"),
        reasons=reasons(differences),
    )
