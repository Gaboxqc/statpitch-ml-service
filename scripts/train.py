"""Train the goal model end to end and register the artifact (Roadmap §1).

    python scripts/train.py [--dry-run] [--params '{"max_depth": 5}'] [--notes "..."]

Before this script the project had a real model and no way to produce one:
`GoalModel.fit` was called only from `tests/test_goals.py`, nothing was saved,
and the deployed API served a different inference path entirely. One command now
goes from the stored results to a versioned, registered artifact.

The logic lives in `statpitch.models.training`; this file is argument parsing,
file IO and registry bookkeeping. Everything with a correctness requirement is
importable and tested.

**Registering is not promoting.** Without `--gate` an artifact is recorded with
its scores and left for a deliberate decision, because a pipeline that promotes
whatever it just built is a mechanism for shipping a regression quietly. With
`--gate`, a model that is not worse than the live one is written to
`models/live.json`. That is live only once it is pushed, and the last step of
retrain.yml then moves the label in MLflow (`scripts/promote_model.py --label`).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

import pandas as pd

from statpitch import decision_config, paths
from statpitch.data import store
from statpitch.features import build as fb
from statpitch.features import pipeline
from statpitch.models import live, registry, tracking, training
from statpitch.models.goals import DEFAULT_PARAMS

log = logging.getLogger("train")


#: How old the newest result may be before a gated retrain refuses. Long enough
#: for an international break, short enough to catch a broken feed in a month.
MAX_RESULT_AGE_DAYS = 24

#: Months in which no league is playing and old results are expected.
OFF_SEASON = (6, 7, 8)

#: Seasons scored by walk-forward. Eight is about 23,000 matches; going further
#: back mostly measures how the model does without shots or prices to learn from.
DEFAULT_FOLDS = 8


def _is_stale(results_through: pd.Timestamp, today: pd.Timestamp | None = None) -> bool:
    today = today or pd.Timestamp.today().normalize()
    if today.month in OFF_SEASON:
        return False
    return (today - results_through).days > MAX_RESULT_AGE_DAYS


def _input_checksums() -> dict[str, str]:
    files = [f(table) for table in store.TABLES for f in (store.archive_file, store.season_file)]
    return {
        str(path.relative_to(paths.processed_dir())): registry.checksum(path)
        for path in files if path.exists()
    }


def _against_incumbent(incumbent, frame, seasons, first_fold, losses) -> dict:
    """Refit the incumbent's recipe on today's folds and compare match by match.

    Its registered score came from other rows and possibly other leagues, so the
    two published means are not comparable.
    """
    log.info("refitting the incumbent %s on the same folds", incumbent.version)
    theirs: list[pd.Series] = []
    training.walk_forward(
        frame, seasons, list(incumbent.feature_columns), incumbent.params,
        min_train_seasons=first_fold, linear=incumbent.linear, losses=theirs,
    )
    paired = training.compare(losses, theirs)
    log.info(
        "paired: %+.5f log-loss vs the incumbent over %d matches (t=%+.2f)",
        paired["improvement"], paired["n"], paired["t"],
    )
    return paired


def _open_tracking(required: bool) -> bool:
    """Whether this run will be recorded in MLflow.

    Checked before training, so that a missing secret costs seconds and not a
    whole run. A gated run can change the live model, so it must be recorded.
    """
    if not required and not tracking.configured():
        log.warning("%s is not set; this run will not be in MLflow", tracking.URI_VARIABLE)
        return False
    tracking.connect()
    return True


def _check_live() -> None:
    """Raise unless `live.json` and MLflow name the same live version.

    They differ when a job pushed the file and then failed to move the label. The
    gate would then compare against a model that nobody is being served.
    """
    file = live.read().version if live.path().exists() else None
    label = tracking.live_version()
    if file != label:
        raise tracking.TrackingError(
            f"{live.FILENAME} says {file} is live and MLflow says {label}. Run the "
            '"Promote a model" job with the version that should be live.'
        )


def _register(
    models: registry.Registry,
    entry: registry.Entry,
    decision: registry.GateDecision | None,
    *,
    tracked: bool,
) -> None:
    """Record the run, then register it, then make it live if the gate said so.

    MLflow comes first: if it fails nothing else has changed, and no model can go
    live without a record of how it was made.

    `live.json` is written last, and on GitHub it counts only once it is pushed.
    The registry keeps saying the same, as a backup until it is removed.
    """
    if tracked:
        tracking.record(entry, decision)
    models.add(entry)
    promote = decision is not None and decision.promote
    if promote:
        models.promote(entry.version)
    models.save()
    if promote:
        live.write(entry.version)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Evaluate and report; write no artifact.")
    parser.add_argument("--params", default=None,
                        help="JSON overrides for the XGBoost parameters.")
    parser.add_argument(
        "--gate", action="store_true",
        help="Apply the promotion gate (Roadmap §11.2) and promote only if the "
             "candidate is not worse than the incumbent. Without this, training "
             "registers and never promotes.",
    )
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS,
                        help="How many recent seasons to score by walk-forward.")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    tracked = False
    if not args.dry_run:
        try:
            tracked = _open_tracking(required=args.gate)
            if args.gate:
                _check_live()
        except (tracking.TrackingError, live.LiveError) as error:
            log.error("%s", error)
            return 1

    built = pipeline.assemble()
    frame = built.history
    frame = frame[frame["result"].notna()].reset_index(drop=True)
    results_through = str(built.results_through.date())
    log.info("features built from results through %s", results_through)
    if args.gate and _is_stale(built.results_through):
        # A retrain on frozen inputs is indistinguishable from a healthy one in
        # the log, and four of them went by unnoticed.
        log.error(
            "the newest result is %s, over %d days old. Run "
            "`python -m statpitch.ops.jobs refresh_results` first; retraining on "
            "unchanged data would only register the same model again.",
            results_through, MAX_RESULT_AGE_DAYS,
        )
        return 1

    holdout = decision_config.config().benchmark.model_holdout_season
    seasons = training.eligible_seasons(frame, holdout)
    training.assert_holdout_untouched(seasons, holdout)
    if len(seasons) <= training.DEFAULT_MIN_TRAIN_SEASONS:
        log.error("only %d eligible seasons; too few for a fold", len(seasons))
        return 1

    columns = fb.feature_columns(frame)
    params = {**DEFAULT_PARAMS, **(json.loads(args.params) if args.params else {})}
    eligible = frame[frame["season"].isin(seasons)].reset_index(drop=True)

    log.info(
        "training on %d rows, %d features, seasons %s..%s (holdout %s excluded)",
        len(eligible), len(columns), seasons[0], seasons[-1], holdout,
    )

    first_fold = max(
        training.DEFAULT_MIN_TRAIN_SEASONS, len(seasons) - args.folds
    )
    losses: list[pd.Series] = []
    folds = training.walk_forward(
        eligible, seasons, columns, params,
        min_train_seasons=first_fold, linear=True, losses=losses,
    )
    summary = training.aggregate(folds)
    if not summary:
        log.error("no fold produced a usable score")
        return 1
    log.info(
        "walk-forward: log_loss %.4f +/- %.4f  brier %.4f  ece %.4f over %d folds (%d rows)",
        summary["mean_log_loss"], summary["std_log_loss"],
        summary["mean_brier"], summary["mean_ece"],
        summary["folds"], summary["total_validation_rows"],
    )

    market = training.market_comparison(
        losses,
        training.market_losses(
            store.load("closing_odds"), eligible, decision_config.config().devig_method
        ),
        eligible,
    )
    for name, row in market.items():
        log.info(
            "vs closing line, %-15s model %.4f  market %.4f  gap %+.4f (n=%d)",
            name, row["model"], row["market"], row["gap"], row["n"],
        )

    # The shipped artifact sees every eligible season. The folds above are how it
    # is judged; this is what would get served.
    final = training.fit_model(eligible, columns, params, linear=True)
    in_sample = training.score(final, eligible)
    log.info(
        "final model in-sample log_loss %.4f (not a generalisation estimate)",
        in_sample["log_loss"],
    )

    if args.dry_run:
        log.info("dry run — no artifact written")
        return 0

    sha, dirty = registry.git_sha()
    version = registry.version_for(sha)
    destination = paths.models_dir() / version
    final.save(destination)

    entry = registry.Entry(
        version=version,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=sha,
        git_dirty=dirty,
        train_seasons=seasons,
        validation_seasons=[f["validation_season"] for f in folds],
        holdout_season=holdout,
        holdout_touched=False,
        feature_columns=columns,
        n_features=len(columns),
        n_train_rows=int(len(eligible)),
        params=params,
        input_checksums=_input_checksums(),
        linear=True,
        results_through=results_through,
        metrics={
            "walk_forward": summary,
            "vs_market": market,
            "folds": folds,
            "final_in_sample": in_sample,
        },
        notes=args.notes,
    )

    models = registry.Registry.load(paths.models_dir())
    existing = next((e for e in models.entries if e.version == version), None)
    if existing is not None:
        # Same day, same commit, same inputs: this is the artifact that is already
        # registered, rebuilt. The weekly workflow retrains from a checkout that
        # has no boosters (they are gitignored), so it lands here on any week the
        # code and data have not moved. Re-registering would either raise or
        # invent a second identity for one model.
        if existing.input_checksums == entry.input_checksums:
            log.info(
                "%s is already registered with identical inputs; rebuilt the "
                "artifact and left the registry unchanged", version,
            )
            return 0
        log.error(
            "%s is registered but its recorded input checksums differ from this "
            "run's. Same commit and day, different data — commit the data change "
            "so the version can differ too.", version,
        )
        return 1

    if args.gate:
        paired = None
        incumbent = tracking.live_entry()
        if incumbent is not None:
            paired = _against_incumbent(incumbent, eligible, seasons, first_fold, losses)
            entry.metrics["paired_vs_incumbent"] = {
                "incumbent": incumbent.version, **paired,
            }
        decision = registry.gate(entry, incumbent, paired=paired)
        entry.notes = "; ".join(filter(None, [entry.notes, f"gate: {decision.reason}"]))
        _register(models, entry, decision, tracked=tracked)
        if decision.promote:
            log.info("gate passed, promoted %s — %s", version, decision.reason)
        else:
            log.warning(
                "gate refused %s, keeping %s — %s",
                version, decision.incumbent or "nothing", decision.reason,
            )
        return 0

    _register(models, entry, None, tracked=tracked)

    log.info("wrote %s and registered %s (not promoted)", destination, version)
    if dirty:
        log.warning(
            "the working tree was dirty; this artifact cannot be reproduced from "
            "%s alone, and the registry records that", sha[:8],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
