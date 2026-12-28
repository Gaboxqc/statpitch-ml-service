"""Make a trained model the live one, or go back to an earlier one.

    python scripts/promote_model.py goals-20261227-cfc07e27
    python scripts/promote_model.py --label

It normally runs as the "Promote a model" job, in two steps with a push between:

1. With a version, it checks that MLflow has its run and GitHub has its model
   file, then writes `models/live.json`. The daily predictions read that file.
2. With `--label`, it moves the `live` label in MLflow to the version the file
   names. A retrain ends with the same step.

The label moves after the push, so MLflow never calls a model live that failed to
reach the site. If it is the label that fails, the next retrain refuses to start,
and running the job for that version puts it right.

Both need `MLFLOW_TRACKING_URI`. The MLflow screen lists the versions (README,
"Training runs").
"""

from __future__ import annotations

import argparse
import logging

from statpitch.models import live, release, tracking

log = logging.getLogger("promote")


def _page(version: str) -> str:
    page = release.published().get(version)
    if page is None:
        raise release.ReleaseError(
            f"{version} has no model file on GitHub, so nothing could predict with it"
        )
    return page


def _promote(version: str) -> None:
    """Write `live.json`, after checking everything that could stop the model."""
    _page(version)
    tracking.connect()
    tracking.run_of(version)
    live.write(version)
    log.info("%s says %s is live", live.FILENAME, version)


def _move_label() -> None:
    version = live.read().version
    page = _page(version)
    tracking.connect()
    tracking.move_live(version, page)
    log.info("%s is live in MLflow", version)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("version", nargs="?", help="The version to make live.")
    action.add_argument("--label", action="store_true",
                        help="Move the label in MLflow to the version in live.json.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.label:
            _move_label()
        else:
            _promote(args.version)
    except (live.LiveError, release.ReleaseError, tracking.TrackingError) as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
