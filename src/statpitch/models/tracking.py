"""Write each training run to MLflow, stored in Postgres (decisions/001).

There is no MLflow server. The client writes straight to the database named in
`MLFLOW_TRACKING_URI`, and the MLflow screen is started on a laptop when someone
wants to look (README, "Training runs").

Metrics keep the names they have in `registry.Entry`, joined with dots, so that
`metrics["vs_market"]["all"]["gap"]` is `vs_market.all.gap`. The registry's
numbers can then be compared with MLflow's by name. Per-season scores share one
name and use the season's first year as the step, which MLflow draws as a line.

No files are logged. Without a server MLflow would keep them on the machine that
trained, and a GitHub runner is deleted minutes later. Boosters stay in GitHub
Releases, and each version in MLflow's model list links to its release.

Only training imports this. MLflow itself is imported on use, because it takes
seconds to load and nothing else needs it.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any

from statpitch.models import registry, training

log = logging.getLogger(__name__)

URI_VARIABLE = "MLFLOW_TRACKING_URI"
EXPERIMENT = "goal-model"

#: The model in MLflow's model list, and the label on the version being served.
#: MLflow lets a label point at one version only, so two can never be live.
MODEL = "goal-model"
LIVE = "live"

#: What a version without a release has in place of its link.
NO_FILE = "none"

#: Set on runs copied from the registry instead of recorded while training.
COPIED = "copied_from"

#: SQLite is for tests and trying things out.
DATABASES = ("postgresql://", "sqlite:///")


class TrackingError(RuntimeError):
    pass


def configured() -> bool:
    """GitHub passes a secret that does not exist as an empty string."""
    return bool(os.environ.get(URI_VARIABLE, "").strip())


def connect() -> None:
    """Open the database, creating MLflow's tables the first time.

    Raises if it cannot be reached. MLflow retries for about two minutes first.
    """
    uri = os.environ.get(URI_VARIABLE, "").strip()
    if not uri:
        raise TrackingError(f"{URI_VARIABLE} is not set, so the run cannot be recorded")
    if not uri.startswith(DATABASES):
        # MLflow takes anything else for a folder name and would record the run
        # on a disk that is about to be deleted. The value is a credential, so
        # the message must not repeat it.
        raise TrackingError(
            f"{URI_VARIABLE} must start with postgresql://. Copy only the connection "
            "string, without `psql` or quotes around it."
        )

    # Read when MLflow is imported: no usage data to its makers, and no log lines
    # addressed to coding agents.
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)


def log_run(
    entry: registry.Entry,
    decision: registry.GateDecision | None = None,
    *,
    copied_from: str | None = None,
) -> str:
    """Record one trained model and return MLflow's run ID. Call `connect` first.

    `copied_from` names where an older entry comes from. Its run is dated when the
    model was trained, so that MLflow lists it in the right place.
    """
    import mlflow

    metrics, tags = _flatten(
        {name: value for name, value in entry.metrics.items() if name != "folds"}
    )
    tags.update(
        version=entry.version,
        created_at=entry.created_at,
        git_sha=entry.git_sha,
        git_dirty=str(entry.git_dirty),
        notes=entry.notes,
    )
    # The name MLflow's own screen reads the commit from.
    tags["mlflow.source.git.commit"] = entry.git_sha
    if decision is not None:
        tags["gate"] = "passed" if decision.promote else "refused"
        tags["gate_reason"] = decision.reason

    trained = None
    existing = None
    if copied_from is not None:
        trained = int(datetime.fromisoformat(entry.created_at).timestamp() * 1000)
        existing = mlflow.MlflowClient().create_run(
            experiment_id(), start_time=trained, run_name=entry.version,
            tags={COPIED: copied_from},
        ).info.run_id

    with mlflow.start_run(run_id=existing, run_name=entry.version) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(_settings(entry))
        mlflow.log_metrics(metrics)
        for fold in entry.metrics.get("folds", []):
            mlflow.log_metrics(
                {f"folds.{name}": float(value) for name, value in fold.items()
                 if isinstance(value, int | float)},
                step=training.season_start(fold["validation_season"]),
            )
    if trained is not None:
        # Otherwise MLflow would say that the training took months.
        mlflow.MlflowClient().set_terminated(run.info.run_id, end_time=trained)
    log.info("recorded %s in MLflow as run %s", entry.version, run.info.run_id)
    return run.info.run_id


def record(entry: registry.Entry, decision: registry.GateDecision | None = None) -> None:
    """Record a trained model. Nothing here makes it live.

    A model that is not being promoted joins the model list now, without a file.
    One that passed the gate joins in `move_live`, once its file has been
    uploaded, because MLflow never lets the link to it be changed.

    An earlier job may have recorded this version and failed before it pushed.
    What that job left behind is replaced, so a version keeps one run and one
    place in the list.
    """
    import mlflow

    client = mlflow.MlflowClient()
    if live_version() == entry.version:
        raise TrackingError(f"{entry.version} is live in MLflow and cannot be replaced")
    for listed in versions():
        if listed.tags.get("version") == entry.version:
            log.warning("replacing %s, left by a job that did not finish", entry.version)
            client.delete_model_version(MODEL, listed.version)
    # By name, because a run cut off early does not have its version yet.
    for run in client.search_runs(
        [experiment_id()], f"attributes.run_name = '{entry.version}'"
    ):
        client.delete_run(run.info.run_id)
    run_id = log_run(entry, decision)
    if decision is None or not decision.promote:
        add_version(entry.version, run_id)


def versions() -> list[Any]:
    """The versions in MLflow's model list, oldest first."""
    import mlflow

    found = mlflow.MlflowClient().search_model_versions(f"name = '{MODEL}'", max_results=1000)
    return sorted(found, key=lambda listed: int(listed.version))


def add_version(version: str, run_id: str, page: str = NO_FILE) -> None:
    """Add a run to the model list, with a link to the release of its model file."""
    import mlflow

    client = mlflow.MlflowClient()
    if not client.search_registered_models(f"name = '{MODEL}'"):
        client.create_registered_model(MODEL)
    client.create_model_version(
        MODEL, source=page, run_id=run_id,
        tags={"version": version, "model_file": "missing" if page == NO_FILE else "release"},
    )


def run_of(version: str) -> str:
    """The ID of a version's run. Raises unless it has exactly one that finished."""
    import mlflow

    found = mlflow.MlflowClient().search_runs(
        [experiment_id()], f"tags.version = '{version}' and attributes.status = 'FINISHED'"
    )
    if len(found) != 1:
        raise TrackingError(f"{version} has {len(found)} finished runs in MLflow instead of 1")
    return found[0].info.run_id


def _live() -> Any | None:
    import mlflow

    client = mlflow.MlflowClient()
    models = client.search_registered_models(f"name = '{MODEL}'")
    number = models[0].aliases.get(LIVE) if models else None
    return client.get_model_version(MODEL, str(number)) if number is not None else None


def live_version() -> str | None:
    """The version with the `live` label, if any has it."""
    listed = _live()
    return listed.tags["version"] if listed is not None else None


def move_live(version: str, page: str) -> None:
    """Put the `live` label on one version, which takes it off any other.

    `page` is the release that holds its model file.
    """
    import mlflow

    client = mlflow.MlflowClient()
    run_id = run_of(version)
    if version not in {listed.tags.get("version") for listed in versions()}:
        add_version(version, run_id, page)
    (listed,) = [found for found in versions() if found.tags.get("version") == version]
    client.set_model_version_tag(MODEL, listed.version, "model_file", "release")
    client.set_registered_model_alias(MODEL, LIVE, listed.version)


def live_entry() -> registry.Entry | None:
    """The live model as training recorded it, for the gate to compare against.

    Its scores are left out, except the walk-forward ones that the gate reads.
    """
    import mlflow

    listed = _live()
    if listed is None:
        return None
    data = mlflow.MlflowClient().get_run(listed.run_id).data
    settings = dict(data.params)
    checksums = {
        name.removeprefix("sha256."): settings.pop(name)
        for name in list(settings) if name.startswith("sha256.")
    }
    recorded = {name: _value(settings.pop(name)) for name in RECORDED}
    return registry.Entry(
        version=data.tags["version"],
        created_at=data.tags["created_at"],
        git_sha=data.tags["git_sha"],
        git_dirty=data.tags["git_dirty"] == "True",
        notes=data.tags.get("notes", ""),
        promoted=True,
        **recorded,
        # Everything else in a run is a setting of the model itself.
        params={name: _value(text) for name, text in settings.items()},
        input_checksums=checksums,
        metrics={"walk_forward": {
            name.removeprefix("walk_forward."): value
            for name, value in data.metrics.items() if name.startswith("walk_forward.")
        }},
    )


def experiment_id() -> str:
    import mlflow

    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise TrackingError(f"MLflow has no experiment {EXPERIMENT!r}; call connect first")
    return experiment.experiment_id


#: The entry's own fields among a run's settings, next to the model's parameters.
RECORDED = (
    "linear", "train_seasons", "validation_seasons", "holdout_season", "holdout_touched",
    "feature_columns", "n_features", "n_train_rows", "results_through",
)


def _value(text: str) -> Any:
    """Undo `str`, which is how MLflow stores every setting."""
    words = {"True": True, "False": False, "None": None}
    if text in words:
        return words[text]
    try:
        return json.loads(text)
    except ValueError:
        return text


def _settings(entry: registry.Entry) -> dict[str, Any]:
    return {
        **entry.params,
        "linear": entry.linear,
        "train_seasons": json.dumps(entry.train_seasons),
        "validation_seasons": json.dumps(entry.validation_seasons),
        "holdout_season": entry.holdout_season,
        "holdout_touched": entry.holdout_touched,
        "feature_columns": json.dumps(entry.feature_columns),
        "n_features": entry.n_features,
        "n_train_rows": entry.n_train_rows,
        "results_through": entry.results_through,
        **{f"sha256.{name}": digest for name, digest in entry.input_checksums.items()},
    }


def _flatten(tree: dict[str, Any], prefix: str = "") -> tuple[dict[str, float], dict[str, str]]:
    """Numbers as metrics, anything else as tags, both under dotted names."""
    metrics: dict[str, float] = {}
    tags: dict[str, str] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            inner_metrics, inner_tags = _flatten(value, f"{name}.")
            metrics.update(inner_metrics)
            tags.update(inner_tags)
        elif isinstance(value, int | float):
            metrics[name] = float(value)
        else:
            tags[name] = value if isinstance(value, str) else json.dumps(value)
    return metrics, tags
