"""Copy the registry's versions into MLflow and check every number.

    python scripts/move_registry.py

It needs `MLFLOW_TRACKING_URI`, which only GitHub has, so it normally runs as the
"Move models to MLflow" job.

1. Copy each version that has no run yet.
2. List all of them as versions of one MLflow model, oldest first.
3. Put the `live` label on the version the registry serves.
4. Read everything back and compare it with the registry.

The registry is only read. Running it again skips what is already there. A copy
that was cut off is replaced, but a run that training recorded is never touched.

It is temporary: it goes when `models/registry.json` does (docs/production/tasks.md,
task 10).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from statpitch import paths
from statpitch.models import registry, release, tracking, training

log = logging.getLogger("move_registry")

#: What a version without a release has in place of its link.
NO_FILE = "none"


class MoveError(RuntimeError):
    pass


def _runs(client: Any, version: str) -> list[Any]:
    return list(client.search_runs(
        [tracking.experiment_id()], f"tags.version = '{version}'", max_results=1000
    ))


def _finished(client: Any, version: str) -> list[Any]:
    return [run for run in _runs(client, version) if run.info.status == "FINISHED"]


def _listed(client: Any) -> list[Any]:
    """The versions in MLflow's model list, oldest first."""
    found = client.search_model_versions(f"name = '{tracking.MODEL}'", max_results=1000)
    return sorted(found, key=lambda listed: int(listed.version))


def copy_runs(client: Any, entries: list[registry.Entry]) -> dict[str, str]:
    """Give every entry exactly one finished run, and return their IDs."""
    ids: dict[str, str] = {}
    for entry in entries:
        finished = _finished(client, entry.version)
        if len(finished) > 1:
            raise MoveError(
                f"{entry.version} has {len(finished)} finished runs in MLflow: "
                + ", ".join(run.info.run_id for run in finished)
            )
        if finished:
            log.info("%s already has a run", entry.version)
            ids[entry.version] = finished[0].info.run_id
            continue
        # `log_run` sets the version after creating the run, so a copy cut off
        # between the two can only be found by its name.
        for run in client.search_runs(
            [tracking.experiment_id()],
            f"tags.`{tracking.COPIED}` = '{registry.REGISTRY_NAME}' "
            f"and attributes.run_name = '{entry.version}'",
        ):
            log.warning("replacing an unfinished copy of %s", entry.version)
            client.delete_run(run.info.run_id)
        ids[entry.version] = tracking.log_run(entry, copied_from=registry.REGISTRY_NAME)
    return ids


def list_versions(
    client: Any, entries: list[registry.Entry], ids: dict[str, str], pages: dict[str, str]
) -> None:
    """Add every entry to MLflow's model list, linked to its run and its file."""
    if not client.search_registered_models(f"name = '{tracking.MODEL}'"):
        client.create_registered_model(tracking.MODEL)
    present = {listed.tags.get("version") for listed in _listed(client)}
    for entry in entries:
        if entry.version in present:
            continue
        page = pages.get(entry.version)
        if page is None:
            log.warning("%s has no model file on GitHub", entry.version)
        client.create_model_version(
            tracking.MODEL, source=page or NO_FILE, run_id=ids[entry.version],
            tags={"version": entry.version, "model_file": "release" if page else "missing"},
        )


def mark_live(client: Any, version: str) -> None:
    (number,) = [
        listed.version for listed in _listed(client) if listed.tags.get("version") == version
    ]
    client.set_registered_model_alias(tracking.MODEL, tracking.LIVE, number)


def _leaves(tree: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for name, value in tree.items():
        if isinstance(value, dict):
            yield from _leaves(value, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", value


def _text(value: Any) -> str:
    return json.dumps(value) if isinstance(value, list) else str(value)


def _differences(client: Any, entry: registry.Entry, run: Any) -> tuple[int, list[str]]:
    """How many values were compared, and a line for each that differs.

    It reads the entry itself instead of calling the code that wrote the run, so
    that a value the writer drops is noticed here.
    """
    params, metrics, tags = run.data.params, run.data.metrics, run.data.tags
    rest = entry.as_dict()
    folds = rest["metrics"].pop("folds", [])
    rest.pop("promoted")  # the `live` label, compared in `check`

    pairs: list[tuple[str, Any, Any]] = []
    for name, value in _leaves(rest.pop("metrics")):
        number = isinstance(value, int | float)
        pairs.append(
            (name, value, metrics.get(name)) if number else (name, _text(value), tags.get(name))
        )
    for name in ("version", "created_at", "git_sha", "git_dirty", "notes"):
        pairs.append((name, str(rest.pop(name)), tags.get(name)))
    for name, value in rest.pop("params").items():
        pairs.append((name, _text(value), params.get(name)))
    for name, digest in rest.pop("input_checksums").items():
        pairs.append((f"sha256.{name}", digest, params.get(f"sha256.{name}")))
    for name, value in rest.items():
        pairs.append((name, _text(value), params.get(name)))
    if tracking.COPIED in tags:
        trained = int(datetime.fromisoformat(entry.created_at).timestamp() * 1000)
        pairs.append(("start time", trained, run.info.start_time))
    compared = len(pairs)

    # One line per score with a point per season, so an extra season shows too.
    for name in sorted({name for fold in folds for name in fold}):
        points = sorted(
            (training.season_start(fold["validation_season"]), float(fold[name]))
            for fold in folds if isinstance(fold.get(name), int | float)
        )
        if points:
            history = client.get_metric_history(run.info.run_id, f"folds.{name}")
            pairs.append(
                (f"folds.{name}", points, sorted((p.step, p.value) for p in history))
            )
            compared += len(points)

    return compared, [
        f"{entry.version}: {name} is {got!r} in MLflow and {want!r} in the registry"
        for name, want, got in pairs if got != want
    ]


def check(client: Any, entries: list[registry.Entry]) -> tuple[int, list[str]]:
    """Compare MLflow with the registry. Returns the values compared and the problems."""
    compared = 0
    problems: list[str] = []
    listed = _listed(client)
    for entry in entries:
        runs = _finished(client, entry.version)
        if len(runs) != 1:
            problems.append(f"{entry.version}: {len(runs)} finished runs instead of 1")
            continue
        count, differences = _differences(client, entry, runs[0])
        compared += count
        problems += differences

        numbers = [v for v in listed if v.tags.get("version") == entry.version]
        if len(numbers) != 1:
            problems.append(f"{entry.version}: listed {len(numbers)} times instead of once")
        elif numbers[0].run_id != runs[0].info.run_id:
            problems.append(f"{entry.version}: listed with another version's run")

    known = {entry.version for entry in entries}
    problems += [
        f"version {v.version} in MLflow ({v.tags.get('version')}) is not in the registry"
        for v in listed if v.tags.get("version") not in known
    ]

    promoted = [entry.version for entry in entries if entry.promoted]
    aliases = client.get_registered_model(tracking.MODEL).aliases
    live = [v.tags.get("version") for v in listed
            if str(v.version) == str(aliases.get(tracking.LIVE))]
    if len(promoted) != 1 or live != promoted:
        problems.append(f"live is {live} in MLflow and {promoted} in the registry")
    return compared, problems


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    models = registry.Registry.load(paths.models_dir())
    live = models.promoted
    if live is None:
        log.error("the registry has no live version, so there is nothing to mark")
        return 1
    try:
        # Both before anything is written, so a missing login changes nothing.
        pages = release.published()
        tracking.connect()

        import mlflow

        client = mlflow.MlflowClient()
        ids = copy_runs(client, models.entries)
        list_versions(client, models.entries, ids, pages)
        mark_live(client, live.version)
        compared, problems = check(client, models.entries)
    except (MoveError, release.ReleaseError, tracking.TrackingError) as error:
        log.error("%s", error)
        return 1

    for problem in problems:
        log.error("%s", problem)
    if problems:
        return 1
    log.info(
        "all %d versions match the registry (%d values compared); live is %s",
        len(models.entries), compared, live.version,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
