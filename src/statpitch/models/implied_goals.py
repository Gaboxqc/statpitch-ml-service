"""The goal rates a 1X2 price implies.

A de-vigged price is three probabilities. Under a Dixon-Coles matrix those come
from two goal rates, so the pair can be recovered: a price of 1.38 / 5.2 / 7.5 says
about 2.6 goals to 0.9. That is what a bookmaker expected, with the luck of the
actual scoreline taken out.

It is used on matches **already played**, as one more thing observed about a club
(`models.ratings`). The price of the match being predicted is never an input. The
project's finding that the closing line cannot be beaten is untouched by this; what
changes is that the model may learn from what the market thought last week.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

from statpitch.decision import devig

#: Typical fitted low-score correction. The inversion is insensitive to it.
RHO = -0.06
_LOG_RATES = np.linspace(np.log(0.2), np.log(4.5), 70)
_MAX_GOALS = 12

#: Which price describes a match, best first. Later entries reach further back:
#: consensus closing prices begin in 2019/20, the reconstructed panel in 2000/01.
PRICE_PRIORITY = (
    ("close", "odds_avg"),
    ("close", "odds_pinnacle"),
    ("preclose", "odds_avg"),
    ("preclose", "odds_panel_avg"),
)
_SELECTIONS = ["home", "draw", "away"]


def one_x_two(home_rate: np.ndarray, away_rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P(home), P(away)) for arrays of goal rates."""
    goals = np.arange(_MAX_GOALS + 1)
    factorial = np.cumprod(np.r_[1, goals[1:]]).astype(float)
    home = np.exp(-home_rate)[:, None] * home_rate[:, None] ** goals / factorial
    away = np.exp(-away_rate)[:, None] * away_rate[:, None] ** goals / factorial
    matrix = home[:, :, None] * away[:, None, :]
    matrix[:, 0, 0] *= 1 - home_rate * away_rate * RHO
    matrix[:, 0, 1] *= 1 + home_rate * RHO
    matrix[:, 1, 0] *= 1 + away_rate * RHO
    matrix[:, 1, 1] *= 1 - RHO
    matrix /= matrix.sum(axis=(1, 2), keepdims=True)
    row, column = np.indices((_MAX_GOALS + 1, _MAX_GOALS + 1))
    return matrix[:, row > column].sum(axis=1), matrix[:, row < column].sum(axis=1)


@lru_cache(maxsize=1)
def _inverse() -> LinearNDInterpolator:
    home, away = (g.ravel() for g in np.meshgrid(_LOG_RATES, _LOG_RATES, indexing="ij"))
    p_home, p_away = one_x_two(np.exp(home), np.exp(away))
    return LinearNDInterpolator(np.c_[p_home, p_away], np.c_[home, away])


def implied_rates(fair: np.ndarray) -> np.ndarray:
    """(n, 2) goal rates from (n, 3) fair probabilities; NaN outside the grid."""
    return np.exp(_inverse()(fair[:, 0], fair[:, 2]))


def rates_by_match(odds: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """match_id -> implied (home, away) goal rates, from the best price available."""
    if odds.empty:
        return {}
    one_x_two_rows = odds[odds["market"] == "1x2"]
    out: dict[str, tuple[float, float]] = {}
    for snapshot, column in PRICE_PRIORITY:
        if column not in one_x_two_rows.columns:
            continue
        rows = one_x_two_rows[
            (one_x_two_rows["snapshot"] == snapshot)
            & one_x_two_rows[column].notna()
            & ~one_x_two_rows["match_id"].isin(out)
        ]
        if rows.empty:
            continue
        wide = (
            rows.drop_duplicates(["match_id", "selection"])
            .pivot(index="match_id", columns="selection", values=column)
            .reindex(columns=_SELECTIONS)
            .dropna()
        )
        if wide.empty:
            continue
        # Proportional, not the per-competition method: this feeds a rating, where
        # the methods differ by less than one update step, and it is vectorised.
        rates = implied_rates(devig.devig_many(wide.to_numpy(dtype=float), "proportional"))
        good = np.isfinite(rates).all(axis=1)
        out.update(
            zip(wide.index[good], ((float(h), float(a)) for h, a in rates[good]), strict=True)
        )
    return out
