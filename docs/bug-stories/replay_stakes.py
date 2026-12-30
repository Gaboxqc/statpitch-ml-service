"""Replay story 3 of docs/BUG_STORIES.md: the stakes chosen by luck.

Run it from this repo, in a copy of the code and prices from before the fix:

    git worktree add --detach ../before d6b77ee~1
    python docs/bug-stories/replay_stakes.py ../before
    git worktree remove ../before

It builds the card from the 28 December 2026 prices 20 times. Only the seed of the
random draws changes. It takes about 40 seconds.
"""

import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

before = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(before / "src"))
os.chdir(before)

import pandas as pd  # noqa: E402

from statpitch import decision_config, paths  # noqa: E402
from statpitch.decision import card, staking  # noqa: E402

SEEDS = 20
allocate = staking.allocate_slate
slate_size = 0


def with_seed(seed: int):
    def allocate_with_seed(slate, **limits):
        global slate_size
        slate_size = len(slate)
        return allocate(slate, seed=seed, **limits)

    return allocate_with_seed


def main() -> None:
    fixtures = pd.read_parquet(paths.fixtures_file())
    predictions = pd.read_parquet(paths.processed_dir() / "predictions.parquet")
    odds = pd.read_parquet(paths.live_odds_file())
    print("code and data from:", before, "| last prices:", odds["capture_id"].max())

    per_seed, times_staked = [], Counter()
    for seed in range(SEEDS):
        staking.allocate_slate = with_seed(seed)
        built, _ = card.build_card(
            fixtures, predictions, odds, decision_config.config(),
            now=datetime(2026, 12, 28, 13, 53, tzinfo=UTC),
        )
        staked = built[built["stake_fraction"] > 0]
        per_seed.append(len(staked))
        times_staked.update(zip(staked["fixture_id"], staked["selection_key"], strict=True))

    print(f"picks to size: {slate_size}")
    print(f"picks with a stake, per seed: {sorted(per_seed)}")
    print(f"times each pick got one, of {SEEDS}: {sorted(times_staked.values())}")


if __name__ == "__main__":
    main()
