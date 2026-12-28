"""Publish a trained artifact as a GitHub Release asset (Roadmap §10.1).

    python scripts/publish_model.py                 # the live model
    python scripts/publish_model.py goals-2026...   # a specific version

Boosters are gitignored at ~1.7 MB a run, so a fresh checkout names a live
model it does not have. Publishing closes that gap: the weekly refresh
downloads the model instead of spending 2.5 minutes retraining one that has not
changed.

Only a model with its training record (`training.json`, written by train.py) can be
published. Without a training window, metrics and input checksums, a release asset
is a binary nobody can interpret later. The record is part of the uploaded file.
"""

from __future__ import annotations

import argparse
import json
import logging

from statpitch import paths
from statpitch.models import live, release, versions

log = logging.getLogger("publish")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", help="Defaults to the live model.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    version = args.version or live.read().version
    directory = paths.models_dir() / version
    if not (directory / versions.RECORD).exists():
        if version in release.published():
            # A retrain that refused its candidate: the live model did not change.
            log.info("%s was published already", version)
            return 0
        log.error("%s has no %s, so nobody could tell how it was trained",
                  directory, versions.RECORD)
        return 1
    entry = versions.Entry.load(directory)

    if entry.git_dirty:
        # Not refused: a run that produced numbers is worth keeping. But a
        # published asset outlives the working tree that made it, and nobody
        # downloading it later can tell it was unreproducible unless it says so.
        log.warning(
            "%s was built from a dirty tree and cannot be rebuilt from %s alone",
            entry.version, entry.git_sha[:8],
        )

    summary = entry.metrics.get("walk_forward", {})
    notes = "\n".join([
        f"Trained {entry.created_at} from `{entry.git_sha[:8]}`"
        + (" (dirty tree)" if entry.git_dirty else ""),
        "",
        f"- seasons `{entry.train_seasons[0]}`..`{entry.train_seasons[-1]}`, "
        f"holdout `{entry.holdout_season}` excluded",
        f"- {entry.n_train_rows} rows, {entry.n_features} features",
        f"- walk-forward log-loss {summary.get('mean_log_loss', float('nan')):.4f} "
        f"± {summary.get('std_log_loss', float('nan')):.4f} "
        f"over {summary.get('folds', '?')} folds",
        "",
        "Input checksums:",
        "```json",
        json.dumps(entry.input_checksums, indent=2),
        "```",
    ])

    tag = release.publish(entry.version, notes=notes)
    log.info("published %s as %s", entry.version, tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
