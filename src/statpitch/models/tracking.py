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
Releases.

Only training imports this. MLflow itself is imported on use, because it takes
seconds to load and nothing else needs it.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from statpitch.models import registry, training

log = logging.getLogger(__name__)

URI_VARIABLE = "MLFLOW_TRACKING_URI"
EXPERIMENT = "goal-model"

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


def log_run(entry: registry.Entry, decision: registry.GateDecision | None = None) -> str:
    """Record one trained model and return MLflow's run ID. Call `connect` first."""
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

    with mlflow.start_run(run_name=entry.version) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(_settings(entry))
        mlflow.log_metrics(metrics)
        for fold in entry.metrics.get("folds", []):
            mlflow.log_metrics(
                {f"folds.{name}": float(value) for name, value in fold.items()
                 if isinstance(value, int | float)},
                step=training.season_start(fold["validation_season"]),
            )
    log.info("recorded %s in MLflow as run %s", entry.version, run.info.run_id)
    return run.info.run_id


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
