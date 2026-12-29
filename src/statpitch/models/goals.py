"""Expected-goals model feeding the Dixon-Coles matrix (Design §5.1).

Two Poisson models per side — boosted trees over every feature, and a small linear
model over the learned ratings (`rating_glm`) — are averaged on the log scale into
the goal rates `lambda_home` and `lambda_away`. Those rates are the only inputs the score matrix
needs, and the matrix is what every market is derived from, so this model sits
upstream of the entire Decision Layer.

The per-competition goal-environment offset
===========================================

Design §5.1 requires the goal environment to be modelled per competition rather
than pooled, and the measured spread justifies it: Bundesliga runs 3.07 goals per
match against roughly 2.7 in the other four leagues. Pooling would systematically
under-predict German totals and over-predict everyone else's — a bias that lands
squarely on the Over/Under market.

It is implemented as an **offset**, not a feature. XGBoost's `count:poisson`
objective uses a log link, so offsetting by `log(competition mean goals)` makes
the model learn the *ratio* by which a fixture departs from
its competition's baseline, rather than having to rediscover each league's level
from scratch. A one-hot competition feature could in principle learn the same
thing, but it would spend tree splits doing it and would extrapolate badly to a
competition with few matches — which, after Phase 1, describes most of the cups.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor

from statpitch.models import dixon_coles as dc
from statpitch.models.european import EuropeanModel
from statpitch.models.rating_glm import RatingGLM

log = logging.getLogger(__name__)

#: Bumped when the saved layout changes in a way older code cannot read. `load`
#: refuses an unknown schema rather than silently reading a partial model.
#: 2 added the linear half. Schema 1 artifacts still load, as trees alone.
ARTIFACT_SCHEMA = 2
READABLE_SCHEMAS = (1, 2)

#: How much of the blend is the linear half, on the log-rate scale. Equal weights:
#: 0.7 was no better on the selection seasons and worse in the cups, and a fitted
#: weight would be one more thing to overfit.
LINEAR_WEIGHT = 0.5

#: Fallback goal environment for a competition with too little history to
#: estimate one. Roughly the Big-5 average per side.
DEFAULT_GOAL_ENVIRONMENT = 1.35

#: Below this many matches a competition inherits the pooled environment rather
#: than its own noisy estimate.
MIN_COMPETITION_MATCHES = 200

#: Goal rates are clipped before reaching the score matrix. A tree ensemble can
#: emit an implausible rate on a strange feature row, and the matrix would then
#: return a confident nonsense distribution to sixty markets.
LAMBDA_BOUNDS = (0.15, 5.0)

DEFAULT_PARAMS = {
    "objective": "count:poisson",
    "tree_method": "hist",
    "max_bin": 64,
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.025,
    "subsample": 0.7,
    "colsample_bytree": 0.4,
    "min_child_weight": 150,
    "reg_lambda": 10,
    "random_state": 0,
}

#: What every artifact up to 2026-12 was trained with. Kept so the promotion gate
#: can refit an incumbent exactly as it was.
LEGACY_PARAMS = {
    "objective": "count:poisson",
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "random_state": 0,
}


@dataclass
class GoalModel:
    """Paired Poisson regressors plus the per-competition offsets they assume."""

    feature_columns: list[str]
    home_model: XGBRegressor | None = None
    away_model: XGBRegressor | None = None
    environments: dict[str, tuple[float, float]] = field(default_factory=dict)
    pooled_environment: tuple[float, float] = (
        DEFAULT_GOAL_ENVIRONMENT,
        DEFAULT_GOAL_ENVIRONMENT,
    )
    rho: dict[str, float] = field(default_factory=dict)
    #: The linear half, or None for a trees-only model.
    linear: RatingGLM | None = None
    #: True for schema 1 boosters, which were fitted against a `base_margin`.
    margin_trained: bool = False
    #: Predicts UEFA matches in this model's place. It travels in the same artifact, so
    #: that one version still says what is live. None in artifacts before 2026-12-29,
    #: which predict those matches themselves.
    european: EuropeanModel | None = None

    # --- offsets ---------------------------------------------------------

    def environment(self, competition_id: str) -> tuple[float, float]:
        return self.environments.get(competition_id, self.pooled_environment)

    def _offsets(self, competitions: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """log-link base margins, one per row."""
        pairs = [self.environment(c) for c in competitions]
        home = np.log([max(h, 1e-6) for h, _ in pairs])
        away = np.log([max(a, 1e-6) for _, a in pairs])
        return home, away

    # --- fitting ---------------------------------------------------------

    def fit(
        self,
        features: pd.DataFrame,
        home_goals: pd.Series,
        away_goals: pd.Series,
        *,
        params: dict | None = None,
        linear: bool = False,
    ) -> GoalModel:
        if features.empty:
            raise ValueError("cannot fit a goal model on an empty frame")

        counts = features["competition_id"].value_counts()
        self.environments = {}
        for competition_id, n in counts.items():
            if n < MIN_COMPETITION_MATCHES:
                continue
            mask = features["competition_id"] == competition_id
            self.environments[str(competition_id)] = (
                float(home_goals[mask].mean()),
                float(away_goals[mask].mean()),
            )
        self.pooled_environment = (float(home_goals.mean()), float(away_goals.mean()))

        skipped = [c for c, n in counts.items() if n < MIN_COMPETITION_MATCHES]
        if skipped:
            log.info(
                "goals: %d competition(s) below %d matches use the pooled "
                "environment: %s",
                len(skipped), MIN_COMPETITION_MATCHES, sorted(map(str, skipped)),
            )

        home_offset, away_offset = self._offsets(features["competition_id"])
        x = self._matrix(features)
        settings = {**DEFAULT_PARAMS, **(params or {})}

        # A Poisson offset is the same model as fitting goals per unit of exposure
        # with the exposure as weight. xgboost runs that form several times faster
        # than `base_margin`, which decides whether a full backtest takes one
        # minute or ten.
        for name, goals, offset in (
            ("home_model", home_goals, home_offset),
            ("away_model", away_goals, away_offset),
        ):
            exposure = np.exp(offset)
            booster = XGBRegressor(**settings)
            booster.fit(
                x, goals.to_numpy(dtype=float) / exposure, sample_weight=exposure
            )
            setattr(self, name, booster)

        self.margin_trained = False
        self.linear = RatingGLM.fit(features, home_goals, away_goals) if linear else None
        return self

    def fit_rho(
        self, features: pd.DataFrame, home_goals: pd.Series, away_goals: pd.Series
    ) -> GoalModel:
        """Fit the Dixon-Coles rho per competition, given this model's rates.

        Must run after `fit`, because rho is defined relative to the goal rates
        and shifts if those change.
        """
        lambda_home, lambda_away = self.predict(features)
        self.rho = {}
        for competition_id, group in features.groupby("competition_id"):
            idx = features.index.get_indexer(group.index)
            if len(idx) < MIN_COMPETITION_MATCHES:
                continue
            self.rho[str(competition_id)] = dc.fit_rho(
                home_goals.to_numpy()[idx],
                away_goals.to_numpy()[idx],
                lambda_home[idx],
                lambda_away[idx],
            )
        return self

    # --- prediction ------------------------------------------------------

    def _matrix(self, features: pd.DataFrame) -> np.ndarray:
        return features[self.feature_columns].to_numpy(dtype=np.float32, na_value=np.nan)

    def tree_log_rates(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """The boosted half alone, on the log scale."""
        if self.home_model is None or self.away_model is None:
            raise ValueError("goal model is not fitted")
        x = self._matrix(features)
        out = []
        for booster, offset in zip(
            (self.home_model, self.away_model),
            self._offsets(features["competition_id"]),
            strict=True,
        ):
            if self.margin_trained:
                # `base_margin` replaces the booster's intercept rather than adding
                # to it, so this form is only right for a booster fitted with one.
                log_rate = booster.predict(x, base_margin=offset, output_margin=True)
            else:
                log_rate = booster.predict(x, output_margin=True) + offset
            out.append(np.asarray(log_rate, dtype=float))
        return out[0], out[1]

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Per-match goal rates, clipped to a plausible range."""
        rates = []
        for side, log_rate in zip(("home", "away"), self.tree_log_rates(features), strict=True):
            if self.linear is not None:
                log_rate = (
                    LINEAR_WEIGHT * self.linear.log_rate(features, side)
                    + (1.0 - LINEAR_WEIGHT) * log_rate
                )
            rates.append(np.clip(np.exp(log_rate), *LAMBDA_BOUNDS))
        return rates[0], rates[1]

    def score_matrices(self, features: pd.DataFrame) -> list[dc.ScoreMatrix]:
        """One Dixon-Coles matrix per row, using that competition's rho."""
        lambda_home, lambda_away = self.predict(features)
        competitions = features["competition_id"].to_numpy()

        matrices = []
        for lh, la, competition_id in zip(lambda_home, lambda_away, competitions, strict=True):
            rho = self.rho.get(str(competition_id), 0.0)
            # A rho fitted on the competition's average rates can still be out of
            # range for an unusually high-scoring fixture, so clamp per match
            # rather than letting the matrix raise mid-slate.
            low, high = dc.rho_bounds(float(lh), float(la))
            matrices.append(
                dc.score_matrix(float(lh), float(la), float(np.clip(rho, low, high)))
            )
        return matrices

    # --- persistence -----------------------------------------------------

    def save(self, directory) -> None:
        """Write the model as two boosters plus a sidecar of everything else.

        Boosters go through xgboost's own `save_model`, **not pickle**. A pickled
        estimator embeds the exact scikit-learn and Python versions that created
        it and stops loading when either moves; the native format is the one
        xgboost commits to reading back. An artifact that cannot survive a
        runtime upgrade is not an artifact, it is a cache.

        The sidecar carries what the boosters do not: the per-competition
        environments the base_margin offsets are computed from, the fitted rho,
        and the feature column order. All three are as load-bearing as the trees
        — a model reloaded without its environments predicts against the pooled
        goal rate for every competition and looks merely slightly wrong.
        """
        from pathlib import Path

        if self.home_model is None or self.away_model is None:
            raise ValueError("cannot save an unfitted goal model")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.home_model.save_model(directory / "home.json")
        self.away_model.save_model(directory / "away.json")
        (directory / "model.json").write_text(
            json.dumps(
                {
                    "schema": ARTIFACT_SCHEMA,
                    "xgboost_version": xgboost.__version__,
                    "feature_columns": list(self.feature_columns),
                    "environments": {k: list(v) for k, v in self.environments.items()},
                    "pooled_environment": list(self.pooled_environment),
                    "rho": dict(self.rho),
                    "linear": self.linear.as_dict() if self.linear else None,
                    "margin_trained": self.margin_trained,
                    "european": self.european.as_dict() if self.european else None,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory) -> GoalModel:
        """Reload a saved model, refusing a schema it does not understand."""
        from pathlib import Path

        directory = Path(directory)
        meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        schema = meta.get("schema")
        if schema not in READABLE_SCHEMAS:
            raise ValueError(
                f"goal model artifact schema {schema!r} is not one of {READABLE_SCHEMAS}; "
                "retrain rather than loading a shape this code cannot read"
            )

        model = cls(feature_columns=list(meta["feature_columns"]))
        model.environments = {
            str(k): (float(v[0]), float(v[1])) for k, v in meta["environments"].items()
        }
        pooled = meta["pooled_environment"]
        model.pooled_environment = (float(pooled[0]), float(pooled[1]))
        model.rho = {str(k): float(v) for k, v in meta["rho"].items()}

        # Schema 1 predates both keys, and its boosters expect a base_margin.
        model.margin_trained = bool(meta.get("margin_trained", schema == 1))
        if meta.get("linear"):
            model.linear = RatingGLM.from_dict(meta["linear"])
        if meta.get("european"):
            model.european = EuropeanModel.from_dict(meta["european"])

        model.home_model = XGBRegressor()
        model.home_model.load_model(directory / "home.json")
        model.away_model = XGBRegressor()
        model.away_model.load_model(directory / "away.json")
        return model

    def predict_one_x_two(self, features: pd.DataFrame) -> np.ndarray:
        """1X2 probabilities implied by the score matrices, as (n, 3)."""
        return np.array([m.one_x_two() for m in self.score_matrices(features)])
