"""Which formula should answer for a pairing nobody precomputed?

    python scripts/evaluate_served_path.py

The API has two ways to produce goal rates without the full model: a fixed formula
on the Club Elo difference, and the rating regression in
`models/snapshot.RatingSnapshot`. This scores both on the same matches, by kind of
competition. `Predictor.predict` uses the regression for leagues only, and this is
the measurement behind that (MODEL_CARD §14). UEFA matches have a third answer, the
one that is served: `models.european`, reported as `european_model`. `uefa_cups`
compares it with the formula in each cup, over all matches and not only those with
two rated clubs.

The regression is fitted on seasons before the ones scored. Rest and congestion are
zeroed because a hypothetical match has neither. Only matches with a Club Elo
rating on both sides count, which is the formula at its best.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from statpitch import decision_config, paths, taxonomy
from statpitch.features import pipeline
from statpitch.models import elo_rates, european, training
from statpitch.models import entrant_prior as ep
from statpitch.models.entrant_prior import ELO_SCALE
from statpitch.models.rating_glm import RatingGLM
from statpitch.serving import predictor as serving

log = logging.getLogger("evaluate_served_path")

SCORED = training.CARD_VALIDATION_SEASONS


def _losses(rates: tuple[np.ndarray, np.ndarray], frame: pd.DataFrame) -> np.ndarray:
    probabilities = elo_rates.one_x_two(*rates)
    labels = [training.CLASSES.index(r) for r in frame["result"]]
    return -np.log(probabilities[np.arange(len(frame)), labels])


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    built = pipeline.assemble()
    frame = built.history
    training.assert_holdout_untouched(
        list(SCORED), decision_config.config().benchmark.model_holdout_season
    )
    start = min(map(training.season_start, SCORED))
    earlier = frame[frame["season"].map(training.season_start) < start]
    scored = frame[
        frame["season"].isin(SCORED) & frame["home_elo"].notna() & frame["away_elo"].notna()
    ].reset_index(drop=True)
    kind = scored["competition_id"].map(
        {c.competition_id: c.competition_type for c in taxonomy.registry()}
    )

    glm = RatingGLM.fit(earlier, earlier["home_goals"], earlier["away_goals"])
    hypothetical = scored.assign(rest_diff=0.0, congestion_diff=0.0)
    learned = tuple(np.exp(glm.log_rate(hypothetical, side)) for side in ("home", "away"))
    formula = elo_rates.rates_for_frame(
        scored,
        environments=None,
        default_base=(serving.DEFAULT_HOME_RATE, serving.DEFAULT_AWAY_RATE),
        home_advantage=np.where(
            kind == "league",
            serving.LEAGUE_HOME_ADVANTAGE_ELO,
            serving.CUP_HOME_ADVANTAGE_ELO,
        ),
        sensitivity=serving.ELO_GOAL_SENSITIVITY,
        elo_scale=ELO_SCALE,
    )

    losses = pd.DataFrame(
        {"rating_model": _losses(learned, scored), "elo_formula": _losses(formula, scored)}
    )
    unrated_elo = ep.pooled_elo_from_file(paths.data_root() / "entrant_prior.json")
    if unrated_elo is None:
        log.error("no entrant_prior.json; unrated clubs in UEFA matches have no level")
        return 1
    uefa = european.walk_forward(built.european, list(SCORED), unrated_elo)
    served = uefa.set_index("match_id")[european.FITTED]
    losses["european_model"] = served.reindex(scored["match_id"]).to_numpy()
    difference = losses["elo_formula"] - losses["rating_model"]
    out: dict[str, dict] = {}
    for name, rows in losses.groupby(kind):
        gain = difference[rows.index]
        out[name] = {
            **rows.mean().dropna().round(4).to_dict(),
            "gain": round(float(gain.mean()), 4),
            "standard_error": round(float(gain.std() / len(gain) ** 0.5), 4),
            "n": len(rows),
        }
    out["uefa_cups"] = {}
    for cup, rows in uefa.groupby("competition_id"):
        gain = rows[european.FORMULA] - rows[european.FITTED]
        out["uefa_cups"][cup] = {
            "european_model": round(float(rows[european.FITTED].mean()), 4),
            "elo_formula": round(float(rows[european.FORMULA].mean()), 4),
            "gain": round(float(gain.mean()), 4),
            "standard_error": round(float(gain.std() / len(gain) ** 0.5), 4),
            "n": len(rows),
        }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
