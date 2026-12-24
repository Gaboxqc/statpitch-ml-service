"""Export the training feature frame to `data/processed/features.parquet`.

    python scripts/build_features.py [--out PATH]

Training does not read this file. It builds its features from the stored results
through `features.pipeline.assemble`, as live prediction does, so the two cannot
drift apart. The export is for research scripts such as `ablate_features.py`, and
is the one place squad valuations are joined: they were measured to add nothing
(MODEL_CARD §9) and the model does not use them.

The file is derived and is not committed. While it was, it went stale unnoticed:
four monthly retrains fitted the same copy.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from statpitch import paths
from statpitch.data.identity import ClubIndex
from statpitch.features import pipeline

log = logging.getLogger("build_features")

def attach_squad_values(features: pd.DataFrame, index: ClubIndex) -> pd.DataFrame:
    """Join Transfermarkt squad valuations, lagged by one season (Roadmap §4.1).

    **Lagged deliberately.** Transfermarkt's page for a past season does not state
    when within that season its figures were taken, and an end-of-season valuation
    reflects the season it would be used to predict. Each match therefore gets its
    clubs' values from the *previous* season, which is unambiguously known before
    a ball is kicked. A stale feature is weaker; a leaky one is a wrong answer
    that looks like a strong one.

    Absent when a club was in another division the previous year — promotion means
    genuinely no top-flight valuation — which is left null rather than filled.
    Zero would read as "worthless" for exactly the clubs most often underrated.
    """
    path = paths.processed_dir() / "squad_values.parquet"
    if not path.exists():
        log.info("no squad_values.parquet; skipping the valuation join")
        return features

    values = pd.read_parquet(path)
    values = values.dropna(subset=["club_resolved", "total_value_eur"])
    lookup = {
        (index.canonical(club, int(season)), int(season)): float(value)
        for club, season, value in zip(
            values["club_resolved"], values["season_start_year"],
            values["total_value_eur"], strict=True,
        )
    }

    def previous(season: str) -> int:
        return int(str(season).split("-")[0]) - 1

    out = features.copy()
    for side in ("home", "away"):
        out[f"{side}_squad_value"] = [
            lookup.get((str(club), previous(season)))
            for club, season in zip(out[f"{side}_team"], out["season"], strict=True)
        ]

    # Ratio in log space, which is the scale valuations actually vary on: the gap
    # between a 50m and a 100m squad is the gap between 500m and 1bn, not the
    # 450m the raw difference reports.
    home, away = out["home_squad_value"], out["away_squad_value"]
    out["squad_value_log_ratio"] = np.log(home / away)
    out["squad_value_diff"] = home - away

    covered = out["home_squad_value"].notna() & out["away_squad_value"].notna()
    log.info(
        "squad values on %d/%d rows (%.1f%%)",
        int(covered.sum()), len(out), 100 * covered.mean(),
    )
    return out


def build() -> pd.DataFrame:
    built = pipeline.assemble()
    log.info("features from results through %s", built.results_through.date())
    features = attach_squad_values(built.history, built.index)
    log.info("features: %d rows, %d columns", len(features), len(features.columns))
    return features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    features = build()
    destination = paths.processed_dir() / (args.out or "features.parquet")
    features.to_parquet(destination, index=False)
    log.info("wrote %s", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
