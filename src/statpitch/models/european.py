"""Goal rates for Champions League, Europa League and Conference League matches.

The league model compares clubs through results, and clubs from different countries
rarely meet, so it is at its weakest here. Over 2015/16-2021/22 (1,046 matches, each
season predicted from earlier ones) it scored 0.9724 log-loss; the fixed Elo formula
scored 0.9580 and this model 0.9475.

    log E[goals] = base + venue ± Σ b_i · (home − away)

with three inputs: Club Elo at the start of the season, and our own goals and price
ratings. The two sides share every b_i, so what helps one club hurts the other by the
same factor. A few hundred matches a season cannot support more than that.

Why Elo from the start of the season
====================================

Club Elo stopped answering in September 2026, so that is the rating a live match has.
Learning from up-to-date ratings would teach the model a trust that live ones don't
deserve. Our own ratings carry the results since. It cost nothing when measured:
0.9475 against 0.9478 with up-to-date Elo.

The Elo formula has the same shape with fixed numbers, so it is an instance of the
same class (`formula`). `choose` keeps whichever scores better, and nothing after it
needs to know which one that was.

This module is on the API's request path: scikit-learn is imported by `fit` alone.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from statpitch.models import elo_rates

log = logging.getLogger(__name__)

SIDES = ("home", "away")
FITTED, FORMULA = "european_model", "elo_formula"

#: Input -> the feature name an explanation shows for it.
INPUTS = {"elo": "elo_diff", "goals": "rate_goals_sup", "price": "rate_price_sup"}

#: Club Elo's own scale: 400 points is a tenfold change in the odds.
ELO_SCALE = 400.0

#: Matches played as a table and as a tie. The fitted model gives both the same home
#: advantage; the formula does not.
TABLE, KNOCKOUT = "table", "knockout"
TABLE_FORMATS = frozenset({"round_robin", "swiss_league_phase"})

#: Rounds the model is neither fitted nor scored on: out of scope (requirements §5),
#: and full of clubs with no rating.
QUALIFYING = "qualifying"

#: L2 penalty. Four coefficients on thousands of rows: it only breaks collinearity.
PENALTY = 1e-3

#: Seasons the promotion rule scores: the most recent ones it may look at.
CHECK_SEASONS = 3


@dataclass(frozen=True)
class EuropeanModel:
    kind: str
    base: dict[str, float]
    #: Table or knockout -> side -> what playing at a real home ground adds.
    venue: dict[str, dict[str, float]]
    coefficients: dict[str, float]
    #: Stands in for a club that Club Elo does not rate.
    unrated_elo: float

    # --- fitting ---------------------------------------------------------

    @classmethod
    def formula(cls, unrated_elo: float) -> EuropeanModel:
        """The Elo formula `serving.predictor` uses, in this model's terms."""
        from statpitch.serving import predictor as serving

        per_point = serving.ELO_GOAL_SENSITIVITY / serving.ELO_SCALE * math.log(10) / 2
        advantage = {
            TABLE: serving.LEAGUE_HOME_ADVANTAGE_ELO, KNOCKOUT: serving.CUP_HOME_ADVANTAGE_ELO
        }
        return cls(
            kind=FORMULA,
            base={
                "home": math.log(serving.DEFAULT_HOME_RATE),
                "away": math.log(serving.DEFAULT_AWAY_RATE),
            },
            venue={
                kind: {"home": per_point * points, "away": -per_point * points}
                for kind, points in advantage.items()
            },
            coefficients={"elo": per_point * ELO_SCALE, "goals": 0.0, "price": 0.0},
            unrated_elo=unrated_elo,
        )

    @classmethod
    def fit(cls, rows: pd.DataFrame, unrated_elo: float) -> EuropeanModel:
        from sklearn.linear_model import PoissonRegressor

        x = _inputs(rows, unrated_elo).to_numpy()
        at_home = (~rows["neutral_venue"].astype(bool)).to_numpy(dtype=float)
        # Each match is two rows, one per side, so both sides share the coefficients.
        stacked = np.vstack([
            np.column_stack([at_home, x]),
            np.column_stack([np.zeros(len(x)), -x]),
        ])
        goals = np.concatenate([rows["home_goals"], rows["away_goals"]]).astype(float)
        fitted = PoissonRegressor(alpha=PENALTY, max_iter=1000).fit(stacked, goals)
        venue = {"home": float(fitted.coef_[0]), "away": 0.0}
        return cls(
            kind=FITTED,
            base=dict.fromkeys(SIDES, float(fitted.intercept_)),
            venue={TABLE: venue, KNOCKOUT: dict(venue)},
            coefficients=dict(zip(INPUTS, map(float, fitted.coef_[1:]), strict=True)),
            unrated_elo=unrated_elo,
        )

    # --- prediction ------------------------------------------------------

    def base_log_rate(self, rows: pd.DataFrame, side: str) -> np.ndarray:
        """The log rate before the clubs' strength is considered."""
        venue = np.where(
            rows["table_phase"].astype(bool),
            self.venue[TABLE][side], self.venue[KNOCKOUT][side],
        )
        return self.base[side] + np.where(rows["neutral_venue"].astype(bool), 0.0, venue)

    def contributions(self, rows: pd.DataFrame, side: str) -> pd.DataFrame:
        """Each input's share of the log rate; exact, because the model is additive."""
        return self.inputs(rows, side) * pd.Series(self.coefficients)

    def inputs(self, rows: pd.DataFrame, side: str) -> pd.DataFrame:
        sign = 1.0 if side == "home" else -1.0
        return sign * _inputs(rows, self.unrated_elo)

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Goal rates per match. They are used without a Dixon-Coles correction."""
        home, away = (
            np.exp(self.base_log_rate(rows, side)
                   + self.contributions(rows, side).sum(axis=1).to_numpy())
            for side in SIDES
        )
        return home, away

    def predict_one_x_two(self, rows: pd.DataFrame) -> np.ndarray:
        return elo_rates.one_x_two(*self.predict(rows))

    def explanations_frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Both sides' contributions, in the layout of `explain.explanations_frame`.

        An input that nobody measured had no say, so it is not listed.
        """
        records: list[dict[str, Any]] = []
        for side in SIDES:
            values = self.contributions(rows, side).to_numpy()
            shown = self.inputs(rows, side)
            # In points, which is how a reader knows Elo.
            shown["elo"] *= ELO_SCALE
            base = self.base_log_rate(rows, side)
            for i, match_id in enumerate(rows["match_id"]):
                order = np.argsort(-np.abs(values[i]), kind="stable")
                for rank, j in enumerate(j for j in order if values[i, j] != 0.0):
                    records.append({
                        "fixture_id": str(match_id),
                        "side": side,
                        "rank": rank,
                        "feature": list(INPUTS.values())[j],
                        "feature_value": float(shown.iloc[i, j]),
                        "value": float(values[i, j]),
                        "multiplier": math.exp(values[i, j]),
                        "base_log_rate": float(base[i]),
                    })
        return pd.DataFrame.from_records(records)

    # --- storage ---------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EuropeanModel:
        return cls(**raw)


def _inputs(rows: pd.DataFrame, unrated_elo: float) -> pd.DataFrame:
    """Home minus away. A signal nobody measured counts as no difference."""
    home, away = (rows[f"{side}_start_elo"].fillna(unrated_elo) for side in SIDES)
    return pd.DataFrame(
        {
            "elo": (home - away) / ELO_SCALE,
            "goals": rows["rate_goals_sup"].fillna(0.0),
            "price": rows["rate_price_sup"].fillna(0.0),
        },
        index=rows.index,
    ).astype(float)


# --- the promotion rule ------------------------------------------------------

def walk_forward(
    rows: pd.DataFrame, seasons: list[str], unrated_elo: float
) -> pd.DataFrame:
    """Per-match log-loss and Brier score of both models, for the given seasons.

    Each season is predicted by a model fitted on the seasons before it.
    """
    out = []
    for season in seasons:
        earlier, scored = rows[rows["season"] < season], rows[rows["season"] == season]
        if earlier.empty or scored.empty:
            continue
        candidates = {
            FITTED: EuropeanModel.fit(earlier, unrated_elo),
            FORMULA: EuropeanModel.formula(unrated_elo),
        }
        won = np.column_stack([scored["result"] == r for r in ("H", "D", "A")])
        table = {
            "match_id": scored["match_id"], "season": season,
            "competition_id": scored["competition_id"],
        }
        for name, model in candidates.items():
            probabilities = model.predict_one_x_two(scored)
            table[name] = -np.log(np.clip(probabilities[won], 1e-15, 1.0))
            table[f"{name}_brier"] = ((probabilities - won) ** 2).sum(axis=1)
        out.append(pd.DataFrame(table))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def choose(
    rows: pd.DataFrame, seasons: list[str], unrated_elo: float
) -> tuple[EuropeanModel, dict[str, Any]] | None:
    """The model to serve, fitted on `seasons`, and the comparison that decided it.

    The fitted model must be at least as good as the formula on the latest
    `CHECK_SEASONS` of `seasons`; otherwise the formula is served. None when there is
    nothing to compare.

    `seasons` must leave out the holdout, which is the caller's to know.
    """
    rows = rows[rows["season"].isin(seasons) & (rows["stage"] != QUALIFYING)]
    checked = seasons[-CHECK_SEASONS:]
    scores = walk_forward(rows, checked, unrated_elo)
    if scores.empty:
        return None

    gain = scores[FORMULA] - scores[FITTED]
    serve_fitted = bool(gain.mean() >= 0)
    report: dict[str, Any] = {
        "served": FITTED if serve_fitted else FORMULA,
        "seasons": checked,
        "n": len(scores),
        "log_loss": float(scores[FITTED].mean()),
        "formula_log_loss": float(scores[FORMULA].mean()),
        "brier": float(scores[f"{FITTED}_brier"].mean()),
        "formula_brier": float(scores[f"{FORMULA}_brier"].mean()),
        "improvement": float(gain.mean()),
        "standard_error": float(gain.std(ddof=1) / len(gain) ** 0.5),
    }
    model = (
        EuropeanModel.fit(rows, unrated_elo)
        if serve_fitted
        else EuropeanModel.formula(unrated_elo)
    )
    return model, report
