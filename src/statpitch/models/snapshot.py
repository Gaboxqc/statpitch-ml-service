"""The learned ratings as of the latest result, in a form the deployed API can use.

The full goal model needs form, congestion and xgboost, so the API can only quote
it for fixtures predicted offline. A request for any other pairing used to be
answered by a fixed formula on Club Elo. The rating regression
(`models.rating_glm`) needs only the two clubs' ratings, and those are state that
can be written down.

On 2022/23-2023/24, trained on earlier seasons and given no rest or congestion
because a hypothetical match has none, against the Elo formula on the same matches:

    leagues           0.9749 v 0.9889   n = 3,699
    domestic cups     0.9581 v 0.9665   n =   337
    continental cups  0.9753 v 0.9431   n =   388

So it answers for leagues, and domestic cups, too few matches to call, stay with the
formula. Continental ties get `models.european`, carried here beside it.

This module is on the API's request path: standard library, numpy and pandas only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from statpitch.models.european import EuropeanModel
from statpitch.models.rating_glm import RatingGLM
from statpitch.models.ratings import RatingBook

FILENAME = "rating_snapshot.json"

#: Fewer matches than this and a club's rating is mostly its starting value.
MIN_MATCHES = 10


@dataclass
class RatingSnapshot:
    book: RatingBook
    glm: RatingGLM
    season: str
    model_version: str
    results_through: str
    rho: dict[str, float] = field(default_factory=dict)
    #: Any spelling a source uses -> the name the ratings are keyed on.
    aliases: dict[str, str] = field(default_factory=dict)
    #: None when the live artifact has no European model.
    european: EuropeanModel | None = None
    #: Club Elo at the start of the season, which that model reads.
    start_elo: dict[str, float] = field(default_factory=dict)

    def knows(self, club: str) -> bool:
        """Whether the club has enough results behind its rating."""
        name = self.aliases.get(club, club)
        return self.book.signals["goals"].strength(name, self.season)[2] >= MIN_MATCHES

    def rates(
        self, competition_id: str, home: str, away: str, *, neutral: bool = False
    ) -> tuple[float, float, float] | None:
        """(lambda_home, lambda_away, rho), or None when the ratings cannot say."""
        if competition_id not in self.book.signals["goals"].bases:
            return None
        if not (self.knows(home) and self.knows(away)):
            return None
        row = self.book.features(
            competition_id,
            self.aliases.get(home, home),
            self.aliases.get(away, away),
            self.season,
            neutral=neutral,
        )
        frame = pd.DataFrame([{**row, "rest_diff": 0.0, "congestion_diff": 0.0}])
        lambda_home, lambda_away = (
            math.exp(float(self.glm.log_rate(frame, side)[0])) for side in ("home", "away")
        )
        return lambda_home, lambda_away, self.rho.get(competition_id, 0.0)

    def european_rates(
        self, competition_id: str, home: str, away: str, *, neutral: bool, table_phase: bool
    ) -> tuple[float, float, float] | None:
        """(lambda_home, lambda_away, rho) for a UEFA match, or None without a model.

        It answers for a club it has never seen too, as an unrated newcomer. The
        response's `fully_rated` says that.
        """
        if self.european is None:
            return None
        home, away = self.aliases.get(home, home), self.aliases.get(away, away)
        row = {
            **self.book.features(competition_id, home, away, self.season, neutral=neutral),
            "home_start_elo": self.start_elo.get(home, float("nan")),
            "away_start_elo": self.start_elo.get(away, float("nan")),
            "neutral_venue": neutral,
            "table_phase": table_phase,
        }
        lambda_home, lambda_away = self.european.predict(pd.DataFrame([row]))
        return float(lambda_home[0]), float(lambda_away[0]), 0.0

    def save(self, path: Path) -> None:
        """Write clubs seen this season or last; older ratings describe other teams."""
        previous = f"{int(self.season[:4]) - 1}"
        payload: dict[str, Any] = {
            "model_version": self.model_version,
            "results_through": self.results_through,
            "season": self.season,
            "rho": self.rho,
            "glm": self.glm.as_dict(),
            "ratings": self.book.as_dict(since=previous),
            "european": self.european.as_dict() if self.european else None,
            "start_elo": {k: round(v, 2) for k, v in self.start_elo.items()},
        }
        kept = payload["ratings"]["goals"]["clubs"]
        payload["aliases"] = {
            k: v for k, v in sorted(self.aliases.items()) if v in kept and k != v
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> RatingSnapshot:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            book=RatingBook.from_dict(raw["ratings"]),
            glm=RatingGLM.from_dict(raw["glm"]),
            season=raw["season"],
            model_version=raw["model_version"],
            results_through=raw["results_through"],
            rho=raw["rho"],
            aliases=raw["aliases"],
            european=(
                EuropeanModel.from_dict(raw["european"]) if raw.get("european") else None
            ),
            start_elo=raw.get("start_elo", {}),
        )
