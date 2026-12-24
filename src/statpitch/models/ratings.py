"""Attack and defence ratings learned online from the match log.

This is a dynamic Poisson model. Each club carries an attack and a defence
strength on the log-goal scale, a match's expected count is

    log E[home] = base_home(competition) + attack(home) - defence(away)
    log E[away] = base_away(competition) + attack(away) - defence(home)

and after each match both clubs move along the gradient of its Poisson
likelihood. That one update opponent-adjusts, decays old results and shares
information across competitions, which rolling averages do not: three goals
against the champions and three against the bottom club are different evidence,
and a mean over five matches cannot say so.

Why the project needs its own
=============================

`elo_diff` is the strongest feature the goal model has, and it comes from one
third-party API with no fallback. That API stopped answering in early September
2026, so served ratings froze there. It also never supplied most clubs in the
Portuguese, Dutch and Turkish leagues. These ratings need nothing but the results
the project already ingests.

Why more than goals
===================

Goals are few, so a goals-only rating learns slowly. Shots on target are three
times as frequent and are published for all eight leagues; expected goals are
better still, where Understat covers them. The fourth signal, `price`, is the goal
rates implied by the closing odds of matches already played (`models.implied_goals`):
the market's opinion of a club, which moves on injuries and transfers before the
scorelines do. Each signal gets its own rating set,
updated only by matches that measured it, and the downstream model decides how
much to trust each.

The leakage guarantee is the feature builder's: `RatingBook.features` reads state,
`RatingBook.update` changes it, and the caller does them in that order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

#: Starting log-rates for a competition nobody has seen yet, per signal.
DEFAULT_BASE = {
    "goals": (0.40, 0.14),
    "sot": (1.55, 1.35),
    "xg": (0.40, 0.14),
    "price": (0.40, 0.14),
}

SIGNALS = tuple(DEFAULT_BASE)

#: Ratings are clipped here. e^1.5 is 4.5 times the average rate, further than any
#: real club gets; it bounds what one freak result can do to a new club.
MAX_STRENGTH = 1.5


@dataclass(frozen=True)
class RatingConfig:
    """How fast ratings move.

    Chosen on 1X2 log-loss over 2010/11-2021/22, before any goal model saw them.
    The optimum is flat: moving any setting by half its value costs under 0.002, so
    none of these is worth tuning further. The price gain is ten times the goals
    gain because a price is a forecast with the scoreline's luck removed.
    """

    #: Step size for an established club, per signal.
    gain: Mapping[str, float] = field(
        default_factory=lambda: {"goals": 0.020, "sot": 0.030, "xg": 0.030, "price": 0.20}
    )
    #: Extra step for a club with little history, decaying over `warmup` matches.
    #: A promoted club's rating is a guess and should be easy to talk out of.
    warmup_boost: float = 1.5
    warmup: float = 10.0
    #: Fraction of a rating kept across a close season.
    season_carry: float = 0.90
    #: Where a club new to the log starts, on the log scale. Below average, since
    #: a club first seen in a top division was promoted into it.
    entry_attack: float = -0.15
    entry_defence: float = -0.15
    #: How quickly a competition's scoring level is tracked.
    base_gain: float = 0.004


@dataclass
class _Strength:
    attack: float
    defence: float
    matches: int = 0
    season: str | None = None


class SignalRatings:
    """Attack/defence ratings for one signal."""

    def __init__(self, signal: str, config: RatingConfig):
        self.signal = signal
        self.config = config
        self.clubs: dict[str, _Strength] = {}
        self.bases: dict[str, list[float]] = {}

    def _base(self, competition_id: str) -> list[float]:
        base = self.bases.get(competition_id)
        if base is None:
            base = self.bases[competition_id] = list(DEFAULT_BASE[self.signal])
        return base

    def strength(self, club: str, season: str) -> tuple[float, float, int]:
        """Current (attack, defence, matches), with close-season shrinkage applied.

        Reading does not write. A fixture list asks about clubs that may never be
        updated, and a read that changed state would make the answer depend on how
        many times it was asked.
        """
        state = self.clubs.get(club)
        if state is None:
            return self.config.entry_attack, self.config.entry_defence, 0
        carry = 1.0 if state.season == season else self.config.season_carry
        return state.attack * carry, state.defence * carry, state.matches

    def expected(
        self, competition_id: str, home: str, away: str, season: str,
        *, neutral: bool = False,
    ) -> tuple[float, float]:
        base_home, base_away = self._base(competition_id)
        if neutral:
            base_home = base_away = (base_home + base_away) / 2
        h_att, h_def, _ = self.strength(home, season)
        a_att, a_def, _ = self.strength(away, season)
        return math.exp(base_home + h_att - a_def), math.exp(base_away + a_att - h_def)

    def update(
        self, competition_id: str, home: str, away: str, season: str,
        observed_home: float, observed_away: float, *, neutral: bool = False,
    ) -> None:
        expected_home, expected_away = self.expected(
            competition_id, home, away, season, neutral=neutral
        )
        base = self._base(competition_id)
        # Dividing the raw Poisson gradient (observed - expected) by the average
        # rate puts goals and shots on one step-size scale.
        error_home = (observed_home - expected_home) / math.exp(base[0])
        error_away = (observed_away - expected_away) / math.exp(base[1])

        for club, scored, conceded in (
            (home, error_home, error_away), (away, error_away, error_home)
        ):
            attack, defence, matches = self.strength(club, season)
            gain = self.config.gain[self.signal] * (
                1.0 + self.config.warmup_boost * math.exp(-matches / self.config.warmup)
            )
            self.clubs[club] = _Strength(
                attack=_clip(attack + gain * scored),
                defence=_clip(defence - gain * conceded),
                matches=matches + 1,
                season=season,
            )
        if not neutral:
            base[0] += self.config.base_gain * error_home
            base[1] += self.config.base_gain * error_away


def _clip(value: float) -> float:
    return max(-MAX_STRENGTH, min(MAX_STRENGTH, value))


class RatingBook:
    """Every signal's ratings, read and updated together."""

    def __init__(self, config: RatingConfig | None = None):
        self.config = config or RatingConfig()
        self.signals = {name: SignalRatings(name, self.config) for name in SIGNALS}

    def features(
        self, competition_id: str, home: str, away: str, season: str,
        *, neutral: bool = False,
    ) -> dict[str, float]:
        """Rating features for a match that has not been played yet.

        A signal with no history for one of the clubs is NaN rather than a pair of
        entry defaults, so the model can tell "average" from "never measured".
        """
        row: dict[str, float] = {}
        for name, ratings in self.signals.items():
            h_att, h_def, h_n = ratings.strength(home, season)
            a_att, a_def, a_n = ratings.strength(away, season)
            if name != "goals" and (h_n == 0 or a_n == 0):
                for key in ("home", "away", "sup", "total"):
                    row[f"rate_{name}_{key}"] = float("nan")
                continue
            exp_home, exp_away = ratings.expected(
                competition_id, home, away, season, neutral=neutral
            )
            row[f"rate_{name}_home"] = exp_home
            row[f"rate_{name}_away"] = exp_away
            row[f"rate_{name}_sup"] = (h_att + h_def) - (a_att + a_def)
            row[f"rate_{name}_total"] = exp_home + exp_away
        return row

    def update(
        self, competition_id: str, home: str, away: str, season: str,
        observed: Mapping[str, tuple[float, float] | None], *, neutral: bool = False,
    ) -> None:
        """Learn from a played match. A signal the match lacks is left alone."""
        for name, ratings in self.signals.items():
            pair = observed.get(name)
            if pair is None or any(v is None or v != v for v in pair):
                continue
            ratings.update(
                competition_id, home, away, season,
                float(pair[0]), float(pair[1]), neutral=neutral,
            )

    def as_dict(self, since: str = "") -> dict:
        """Current state. `since` drops clubs last seen before that season."""
        return {
            name: {
                "bases": ratings.bases,
                "clubs": {
                    club: [round(s.attack, 6), round(s.defence, 6), s.matches, s.season]
                    for club, s in ratings.clubs.items()
                    if (s.season or "") >= since
                },
            }
            for name, ratings in self.signals.items()
        }

    @classmethod
    def from_dict(cls, raw: Mapping, config: RatingConfig | None = None) -> RatingBook:
        book = cls(config)
        for name, ratings in book.signals.items():
            ratings.bases = {k: list(v) for k, v in raw[name]["bases"].items()}
            ratings.clubs = {k: _Strength(*v) for k, v in raw[name]["clubs"].items()}
        return book
