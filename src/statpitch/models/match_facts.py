"""What a written explanation may say about one match (R6, decision 008).

Whoever writes the text, an AI model or a template, gets a `MatchFacts` and nothing
else. A fact that isn't here can't be in the text.

The reasons come from `reasons`, which needs the model and the training packages. This
module needs neither, because the deployed API also uses it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from statpitch import taxonomy

Side = Literal["home", "away"]
Favours = Literal["home", "away", "neither"]

HOME_ADVANTAGE = "home_advantage"
#: Inputs that fit no sentence. They count in the sum and are never named.
OTHER = "other"

#: What each signal is, in words a reader knows. A signal without words is never named.
WORDS: Mapping[str, str] = {
    HOME_ADVANTAGE: "playing at home",
    "goals": "the record of goals scored and conceded in past matches",
    "odds": "bookmakers' closing odds in past matches",
    "shots": "shots on target in past matches",
    "xg": "expected goals (xG) in past matches",
    "elo": "the Club Elo rating",
    "rest": "rest between matches",
}

#: A smaller reason moves the ratio of the two clubs' goals by less than 5%.
MIN_STRENGTH = 0.05
MAX_REASONS = 3
#: A bar for less than 1% says nothing.
MIN_DRAWN = 0.01

#: Home and away chances closer than this are "no clear favourite".
CLOSE = 0.05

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


def reasons(differences: Mapping[str, float]) -> tuple[Reason, ...]:
    """The strongest differences of one match, without the ones too small to matter.

    Home advantage is what the signals leave over, so it can come out negative. "Playing
    at home favours the visitors" makes no sense, so then it isn't named.
    """
    found = [
        Reason(signal, "home" if value > 0 else "away", abs(value))
        for signal, value in differences.items()
        if signal in WORDS and math.isfinite(value) and abs(value) >= MIN_STRENGTH
        and not (signal == HOME_ADVANTAGE and value < 0)
    ]
    return tuple(sorted(found, key=lambda r: -r.strength)[:MAX_REASONS])


def breakdown(
    differences: Mapping[str, float], *, neutral_venue: bool
) -> tuple[Reason, ...]:
    """Every reason of one match, for the website's bars: strongest first.

    Unlike `reasons` this leaves nothing out. What is too small to draw or can't be
    said, such as home advantage on a neutral ground, is added up under `OTHER`, so the
    parts make up log(home goals / away goals) to within `MIN_DRAWN`. `OTHER` comes last.
    """
    if not all(math.isfinite(value) for value in differences.values()):
        return ()
    named: dict[str, float] = {}
    rest = 0.0
    for signal, value in differences.items():
        unsayable = signal == HOME_ADVANTAGE and (neutral_venue or value < 0)
        if signal not in WORDS or unsayable or abs(value) < MIN_DRAWN:
            rest += value
        else:
            named[signal] = value
    parts = sorted(named.items(), key=lambda part: -abs(part[1]))
    if abs(rest) >= MIN_DRAWN:
        parts.append((OTHER, rest))
    return tuple(
        Reason(signal, "home" if value > 0 else "away", abs(value))
        for signal, value in parts
    )


def match_facts(
    prediction: Mapping,
    differences: Mapping[str, float],
    *,
    neutral_venue: bool,
) -> MatchFacts:
    """The facts of one match.

    `prediction` is a row of predictions.parquet, which has the names and numbers the
    website shows. `differences` is the match's row from `reasons.centre`. On a neutral ground
    nobody plays at home, whatever the model assumed.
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
        reasons=reasons(differences),
    )
