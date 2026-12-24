"""A Poisson regression on the learned ratings: the linear half of the goal model.

    log E[goals] = b0 + Σ b_i · x_i

where the inputs are the log rates each rating signal expects, plus rest and
congestion. Sixteen coefficients a side.

On the five main leagues it scores better than the boosted trees fitted to every
feature (0.9804 against 0.9826 log-loss over 2018/19-2021/22). The trees are better
in the cups (0.980 against 0.991), where the clubs are too far apart for a linear
rule. `GoalModel` averages the two.

It imports neither scikit-learn nor xgboost unless `fit` is called. The deployed
API excludes both, and this half is small enough to run there, which is what lets a
request for an arbitrary pairing be answered by the model instead of by a formula.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

SIDES = ("home", "away")

#: Signals entering as a departure from the goals rating, with the typical log
#: ratio of that signal to goals. Shots on target run about e^1.05 to a goal.
_RELATIVE_SIGNALS = {"sot": 1.05, "xg": 0.0, "price": 0.0}

#: Rest differences beyond a week mean a season break, not freshness.
MAX_REST_DIFF = 7.0

#: Seasons before this lack shots on target for most leagues.
FIRST_SEASON = 2005

#: L2 penalty. The inputs are few and the rows many, so it only breaks collinearity.
PENALTY = 1e-3


def design(frame: pd.DataFrame, side: str) -> pd.DataFrame:
    """Model inputs for one side's goals.

    A signal nobody measured enters as "agrees with the goals rating", with a flag,
    so an unmeasured league falls back to goals instead of to an average club.
    """
    other = "away" if side == "home" else "home"
    own = np.log(frame[f"rate_goals_{side}"].clip(0.1, 8.0))
    theirs = np.log(frame[f"rate_goals_{other}"].clip(0.1, 8.0))
    columns = {"goals_own": own, "goals_other": theirs}
    for signal, level in _RELATIVE_SIGNALS.items():
        a = np.log(frame[f"rate_{signal}_{side}"].clip(0.05, 20.0)) - level - own
        b = np.log(frame[f"rate_{signal}_{other}"].clip(0.05, 20.0)) - level - theirs
        missing = a.isna() | b.isna()
        columns[f"{signal}_own"] = a.where(~missing, 0.0)
        columns[f"{signal}_other"] = b.where(~missing, 0.0)
        columns[f"{signal}_missing"] = missing.astype(float)
    sign = 1.0 if side == "home" else -1.0
    rest = frame["rest_diff"].fillna(0.0).clip(-MAX_REST_DIFF, MAX_REST_DIFF)
    columns["rest"] = sign * rest
    columns["congestion"] = sign * frame["congestion_diff"].fillna(0.0)
    return pd.DataFrame(columns, index=frame.index).astype(float)


@dataclass
class RatingGLM:
    """Fitted coefficients on the raw inputs, one row per side."""

    intercept: dict[str, float]
    coefficients: dict[str, dict[str, float]]

    @classmethod
    def fit(
        cls, frame: pd.DataFrame, home_goals: pd.Series, away_goals: pd.Series
    ) -> RatingGLM:
        from sklearn.linear_model import PoissonRegressor
        from sklearn.preprocessing import StandardScaler

        recent = frame["season"].str[:4].astype(int) >= FIRST_SEASON
        rows = recent.to_numpy() if recent.any() else np.ones(len(frame), dtype=bool)
        intercept, coefficients = {}, {}
        for side, goals in zip(SIDES, (home_goals, away_goals), strict=True):
            inputs = design(frame, side)[rows]
            scaler = StandardScaler().fit(inputs)
            model = PoissonRegressor(alpha=PENALTY, max_iter=500).fit(
                scaler.transform(inputs), goals.to_numpy(dtype=float)[rows]
            )
            # Undo the scaling, so what is stored applies to raw inputs and the
            # serving side needs no scaler.
            raw = model.coef_ / scaler.scale_
            intercept[side] = float(model.intercept_ - (raw * scaler.mean_).sum())
            coefficients[side] = dict(
                zip(inputs.columns, map(float, raw), strict=True)
            )
        return cls(intercept, coefficients)

    def log_rate(self, frame: pd.DataFrame, side: str) -> np.ndarray:
        return self.intercept[side] + self.contributions(frame, side).sum(axis=1).to_numpy()

    def contributions(self, frame: pd.DataFrame, side: str) -> pd.DataFrame:
        """Each input's share of the log rate; exact, because the model is additive."""
        inputs = design(frame, side)
        weights = self.coefficients[side]
        return inputs[list(weights)] * pd.Series(weights)

    def as_dict(self) -> dict:
        return {"intercept": self.intercept, "coefficients": self.coefficients}

    @classmethod
    def from_dict(cls, raw: Mapping) -> RatingGLM:
        return cls(
            intercept={s: float(raw["intercept"][s]) for s in SIDES},
            coefficients={
                s: {k: float(v) for k, v in raw["coefficients"][s].items()} for s in SIDES
            },
        )
