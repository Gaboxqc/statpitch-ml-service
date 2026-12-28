"""Walk-forward training and evaluation (Roadmap §1).

This lives in the package rather than in `scripts/train.py` for the reason
`ops/jobs.py` already gives for the scheduled jobs: it carries real correctness
requirements, and a script is not unit-testable. The holdout guard in particular
is a claim the project makes about itself (NFR-10) and needs a test proving it
raises, not a comment saying it should.

Walk-forward, not a single split
================================

A model that will be retrained weekly has to be evaluated the way it will run:
fit on everything up to a season, score that season, expand, repeat. One held-out
slice cannot separate a better model from a luckier one, and the promotion gate
of Roadmap §11.2 has to decide exactly that. The per-fold spread is the point —
it is what says whether a difference between two models is larger than the
disagreement between seasons.

The holdout is untouched, and provably so
=========================================

Every season from the holdout onwards is excluded from training and validation.
The holdout is `benchmark.model_holdout_season`. It was 2024/25 until that season
had its single final test (`data/final_test_2024_2025.json`), and is 2025/26 since.
`assert_holdout_untouched` raises before a single tree is fitted.

What this deliberately does not do
==================================

It does not calibrate. MODEL_CARD §3 measured isotonic calibration making this
model *worse* — 0.9852 to 0.9916, fitted out-of-fold across 12,576 matches —
because the matrix derives probabilities from a Poisson process rather than from
a discriminative model's raw scores. Adding a calibration step because it is
conventional would undo a measured result.

It does not tune. `DEFAULT_PARAMS` were chosen from five settings on 2018/19 and
2020/21-2021/22 and confirmed on the two seasons after; see MODEL_CARD §14.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from statpitch.decision import devig
from statpitch.models import calibration
from statpitch.models.goals import DEFAULT_PARAMS, GoalModel

log = logging.getLogger(__name__)

#: 1X2 column order, fixed by `ScoreMatrix.one_x_two`.
CLASSES = ("H", "D", "A")

#: Folds are only meaningful where the validation season has enough matches to
#: separate models. Below this a fold is reported but excluded from the mean.
MIN_FOLD_ROWS = 500

#: Seasons before this have too little history behind them to fit on.
DEFAULT_MIN_TRAIN_SEASONS = 3

#: The seasons MODEL_CARD §1 measured on — "5,306 validation matches (2022/23 and
#: 2023/24)". Scored separately so reproducing the published figure is a computed
#: comparison rather than something a reader eyeballs against a table. The mean
#: over *all* folds is a different and worse number, because it reaches back into
#: seasons with less data and no xG.
CARD_VALIDATION_SEASONS = ("2022-2023", "2023-2024")

#: MODEL_CARD §3, Dixon-Coles + xG, and the de-vigged closing consensus it trails.
CARD_MODEL_LOG_LOSS = 0.9845
CARD_MARKET_LOG_LOSS = 0.9698

#: How far the reproduction may drift before it stops being one. Fold-to-fold
#: spread is ~0.017, so a tighter tolerance would fail on noise.
CARD_TOLERANCE = 0.010


class HoldoutViolation(RuntimeError):
    """A season at or after the holdout reached training or validation."""


def season_start(season: str) -> int:
    return int(str(season).split("-")[0])


def assert_holdout_untouched(seasons, holdout: str) -> None:
    """NFR-10, enforced before anything expensive happens."""
    offenders = sorted({s for s in seasons if season_start(s) >= season_start(holdout)})
    if offenders:
        raise HoldoutViolation(
            f"{offenders} include the untouched holdout {holdout} or a season "
            "after it. NFR-10 reserves it for a single look at the end, and a "
            "model that has seen it cannot provide one."
        )


def eligible_seasons(frame: pd.DataFrame, holdout: str) -> list[str]:
    """Every season strictly before the holdout, oldest first."""
    seasons = sorted(frame["season"].dropna().unique(), key=season_start)
    return [s for s in seasons if season_start(s) < season_start(holdout)]


def score(model: GoalModel, frame: pd.DataFrame) -> dict[str, float]:
    """1X2 log-loss, Brier score, accuracy and ECE for one set of rows."""
    return score_probabilities(model.predict_one_x_two(frame), frame)


def match_losses(probabilities: np.ndarray, frame: pd.DataFrame) -> pd.Series:
    """Per-match 1X2 log-loss, indexed by match_id, for paired comparisons."""
    labels = np.array([CLASSES.index(r) for r in frame["result"]])
    taken = np.clip(probabilities[np.arange(len(labels)), labels], 1e-15, 1.0)
    return pd.Series(-np.log(taken), index=frame["match_id"].to_numpy())


def score_probabilities(probabilities: np.ndarray, frame: pd.DataFrame) -> dict[str, float]:
    labels = np.array([CLASSES.index(r) for r in frame["result"]])
    predicted = probabilities.argmax(axis=1)
    outcomes = calibration.one_hot(labels)
    return {
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1, 2])),
        # Summed over the three outcomes, so 0 is perfect and 2 is worst.
        "brier": float(np.mean(np.sum((probabilities - outcomes) ** 2, axis=1))),
        "accuracy": float((predicted == labels).mean()),
        "ece": float(
            calibration.expected_calibration_error(probabilities, outcomes)
        ),
        "n": int(len(frame)),
    }


def fit_model(
    frame: pd.DataFrame,
    columns: list[str],
    params: dict | None = None,
    *,
    linear: bool = False,
) -> GoalModel:
    """Fit the paired regressors and then rho, which depends on their rates."""
    model = GoalModel(feature_columns=columns).fit(
        frame, frame["home_goals"], frame["away_goals"],
        params={**DEFAULT_PARAMS, **(params or {})}, linear=linear,
    )
    model.fit_rho(frame, frame["home_goals"], frame["away_goals"])
    return model


def walk_forward(
    frame: pd.DataFrame,
    seasons: list[str],
    columns: list[str],
    params: dict | None = None,
    *,
    min_train_seasons: int = DEFAULT_MIN_TRAIN_SEASONS,
    linear: bool = False,
    losses: list[pd.Series] | None = None,
) -> list[dict]:
    """Expanding-window folds: fit on everything earlier, score one season.

    Pass a list as `losses` to also collect each fold's per-match log-loss, which
    is what `compare` needs to judge two models on the same matches.
    """
    folds = []
    for index in range(min_train_seasons, len(seasons)):
        validation_season = seasons[index]
        train_seasons = seasons[:index]
        train = frame[frame["season"].isin(train_seasons)]
        validation = frame[frame["season"] == validation_season]
        if train.empty or validation.empty:
            continue

        model = fit_model(train, columns, params, linear=linear)
        probabilities = model.predict_one_x_two(validation)
        metrics: dict[str, Any] = dict(score_probabilities(probabilities, validation))
        if losses is not None:
            losses.append(match_losses(probabilities, validation))
        metrics.update(
            validation_season=validation_season,
            train_seasons=train_seasons,
            n_train=int(len(train)),
            counted=metrics["n"] >= MIN_FOLD_ROWS,
        )
        log.info(
            "fold %s: log_loss %.4f  accuracy %.4f  ece %.5f  (train %d, val %d)",
            validation_season, metrics["log_loss"], metrics["accuracy"],
            metrics["ece"], len(train), metrics["n"],
        )
        folds.append(metrics)
    return folds


def aggregate(folds: list[dict]) -> dict[str, float]:
    """Mean and spread across counted folds.

    The standard deviation is the point. A promotion gate comparing two models on
    a mean alone promotes noise; the spread says whether a difference is larger
    than the disagreement between seasons.
    """
    counted = [f for f in folds if f.get("counted")]
    if not counted:
        return {}
    out: dict[str, float] = {"folds": len(counted)}
    for metric in ("log_loss", "brier", "accuracy", "ece"):
        values = np.array([f[metric] for f in counted], dtype=float)
        out[f"mean_{metric}"] = float(values.mean())
        out[f"std_{metric}"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    out["total_validation_rows"] = int(sum(f["n"] for f in counted))
    return out


def compare(candidate: list[pd.Series], incumbent: list[pd.Series]) -> dict[str, float]:
    """Paired per-match comparison. Positive `improvement` favours the candidate.

    Two models scored on one match share its luck, so their difference is far less
    noisy than either score. The spread between seasons is 0.018, and judging by it
    let through any candidate up to 0.018 worse, which is more than the whole gap
    between this model and the market.
    """
    a, b = pd.concat(candidate), pd.concat(incumbent)
    shared = a.index.intersection(b.index)
    difference = (b.loc[shared] - a.loc[shared]).to_numpy(dtype=float)
    n = len(difference)
    error = float(difference.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    mean = float(difference.mean()) if n else 0.0
    return {
        "improvement": mean,
        "standard_error": error,
        "t": mean / error if error else 0.0,
        "n": n,
        "candidate_log_loss": float(a.loc[shared].mean()) if n else float("nan"),
        "incumbent_log_loss": float(b.loc[shared].mean()) if n else float("nan"),
    }


def market_losses(odds: pd.DataFrame, frame: pd.DataFrame, method_for) -> pd.Series:
    """Per-match log-loss of the de-vigged consensus close, indexed by match_id.

    `method_for` maps a competition to its de-vig method. Only matches with a full
    consensus closing price appear, so they are the only ones a model may be
    compared with the market on.
    """
    close = odds[
        (odds["snapshot"] == "close") & (odds["market"] == "1x2") & odds["odds_avg"].notna()
    ]
    wide = (
        close.drop_duplicates(["match_id", "selection"])
        .pivot(index="match_id", columns="selection", values="odds_avg")
        .reindex(columns=["home", "draw", "away"])
        .dropna()
    )
    rows = frame[frame["match_id"].isin(wide.index)]
    out = []
    for competition_id, group in rows.groupby("competition_id"):
        prices = wide.loc[group["match_id"]].to_numpy(dtype=float)
        fair = devig.devig_many(prices, method_for(str(competition_id)))
        out.append(match_losses(fair, group))
    return pd.concat(out) if out else pd.Series(dtype=float)


def market_comparison(
    losses: list[pd.Series], market: pd.Series, frame: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """The model against the closing line on identical matches, pooled and by league.

    Identical matches is the point. A log-loss depends on how lopsided the games
    are, so a model scored on more leagues than the market looks better than it for
    free: this one appeared to win by 0.013 that way, while trailing by 0.009.
    """
    model = pd.concat(losses)
    model = model[model.index.isin(market.index)]
    competition = frame.set_index("match_id")["competition_id"].reindex(model.index)
    out = {"all": _against_market(model, market)}
    for competition_id, group in model.groupby(competition):
        out[str(competition_id)] = _against_market(group, market)
    return out


def _against_market(model: pd.Series, market: pd.Series) -> dict[str, float]:
    paired = compare([model], [market])
    return {
        "model": paired["candidate_log_loss"],
        "market": paired["incumbent_log_loss"],
        "gap": -paired["improvement"],
        "standard_error": paired["standard_error"],
        "n": paired["n"],
    }


def card_comparison(folds: list[dict]) -> dict | None:
    """Row-weighted score over the seasons MODEL_CARD §1 measured on.

    Row-weighted rather than a mean of means: the card reports one figure over
    5,306 matches, and averaging two seasons of unequal size answers a slightly
    different question than the one being compared against.

    Returns None when the folds do not cover both seasons, because a partial
    comparison against a published number is worse than none.
    """
    subset = [f for f in folds if f["validation_season"] in CARD_VALIDATION_SEASONS]
    if len(subset) != len(CARD_VALIDATION_SEASONS):
        return None

    rows = sum(f["n"] for f in subset)
    weighted = sum(f["log_loss"] * f["n"] for f in subset) / rows
    return {
        "seasons": [f["validation_season"] for f in subset],
        "n": rows,
        "log_loss": float(weighted),
        "card_log_loss": CARD_MODEL_LOG_LOSS,
        "difference": float(weighted - CARD_MODEL_LOG_LOSS),
        "reproduces": bool(abs(weighted - CARD_MODEL_LOG_LOSS) <= CARD_TOLERANCE),
        "market_log_loss": CARD_MARKET_LOG_LOSS,
        "gap_to_market": float(weighted - CARD_MARKET_LOG_LOSS),
    }
