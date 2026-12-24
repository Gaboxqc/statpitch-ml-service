"""The one evaluation on the reserved 2024/25 season (NFR-10).

    python scripts/final_test.py

Every choice about the model was made on seasons up to 2023/24. This scores the
result once on a season none of those choices could see, and writes what it finds
to `data/final_test_2024_2025.json`. It will not run a second time: a reserved
season that can be re-scored after a change is a validation season.

Fixed before the result was known:

* the model is `scripts/train.py`'s recipe as committed, fitted on every season
  before 2024/25;
* the headline is its 1X2 log-loss minus the closing line's, on the league matches
  that have a consensus closing price;
* the previous model's recipe is fitted and scored the same way, for comparison;
* the result is published whatever it says.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

from statpitch import decision_config, paths
from statpitch.data import store
from statpitch.features import build as fb
from statpitch.features import pipeline
from statpitch.models import registry, training

log = logging.getLogger("final_test")

SEASON = "2024-2025"
#: The model this one replaces.
PREVIOUS = "goals-20261201-54179dcc"


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    destination = paths.data_root() / f"final_test_{SEASON.replace('-', '_')}.json"
    if destination.exists():
        log.error("%s has been scored already; see %s", SEASON, destination)
        return 1
    sha, dirty = registry.git_sha()
    if dirty:
        log.error("commit first, so the result names the exact model it describes")
        return 1

    frame = pipeline.training_frame()
    start = training.season_start(SEASON)
    earlier = frame[frame["season"].map(training.season_start) < start].reset_index(drop=True)
    reserved = frame[frame["season"] == SEASON].reset_index(drop=True)

    model = training.fit_model(earlier, fb.feature_columns(frame), linear=True)
    probabilities = model.predict_one_x_two(reserved)
    ours = training.match_losses(probabilities, reserved)

    old = registry.Registry.load(paths.models_dir()).get(PREVIOUS)
    previous = training.fit_model(
        earlier, list(old.feature_columns), old.params, linear=old.linear
    )
    theirs = training.match_losses(previous.predict_one_x_two(reserved), reserved)

    market = training.market_losses(
        store.load("closing_odds"), reserved, decision_config.config().devig_method
    )
    result = {
        "season": SEASON,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": sha,
        "trained_on": {"rows": len(earlier), "through": earlier["season"].max()},
        "all_matches": {**training.score_probabilities(probabilities, reserved),
                        "n": len(reserved)},
        "vs_market": training.market_comparison([ours], market, reserved),
        "previous_model_vs_market": training.market_comparison([theirs], market, reserved),
        "vs_previous_model": training.compare([ours], [theirs]),
    }
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
