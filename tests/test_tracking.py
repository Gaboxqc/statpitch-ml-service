"""Training runs recorded in MLflow (task 7).

MLflow writes to a temporary SQLite file here, through the same database code it
uses for Postgres.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from statpitch.models import live, registry, tracking

SECRET = "hunter2"


def _entry(version: str = "goals-2") -> registry.Entry:
    return registry.Entry(
        version=version,
        created_at="2026-12-27T00:00:00+00:00",
        git_sha="abc123",
        git_dirty=True,
        train_seasons=["2021-2022", "2022-2023"],
        validation_seasons=["2022-2023", "2023-2024"],
        holdout_season="2025-2026",
        holdout_touched=False,
        feature_columns=["elo_diff", "rest_diff"],
        n_features=2,
        n_train_rows=1000,
        params={"max_depth": 3, "learning_rate": 0.025},
        input_checksums={"season/matches_clean.parquet": "f00d"},
        linear=True,
        results_through="2026-12-22",
        metrics={
            "walk_forward": {"mean_log_loss": 0.97, "mean_brier": 0.57, "mean_ece": 0.013},
            "vs_market": {"all": {"gap": 0.011, "n": 16369}, "ENG.PL": {"gap": 0.009}},
            "folds": [
                {"validation_season": "2022-2023", "train_seasons": ["2021-2022"],
                 "brier": 0.58, "counted": True},
                {"validation_season": "2023-2024", "train_seasons": ["2021-2022"],
                 "brier": 0.56, "counted": True},
            ],
            "paired_vs_incumbent": {"incumbent": "goals-1", "improvement": -0.02},
        },
        notes="retrain.yml",
    )


def _decision(promote: bool) -> registry.GateDecision:
    return registry.GateDecision(
        promote=promote, reason="0.02 worse than goals-1",
        candidate="goals-2", incumbent="goals-1",
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv(tracking.URI_VARIABLE, f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield mlflow.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_tracking_uri(None)


@pytest.fixture
def train(tmp_path, monkeypatch):
    # Promoting writes live.json, which must not be the repository's own.
    monkeypatch.setenv("STATPITCH_MODELS", str(tmp_path))
    path = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runs(client):
    experiment = client.get_experiment_by_name(tracking.EXPERIMENT)
    return client.search_runs([experiment.experiment_id]) if experiment else []


def test_a_run_records_everything_needed_to_explain_its_numbers(client):
    tracking.connect()
    run = client.get_run(tracking.log_run(_entry(), _decision(False)))

    params, metrics, tags = run.data.params, run.data.metrics, run.data.tags
    assert run.info.status == "FINISHED"
    assert params["max_depth"] == "3"
    assert params["results_through"] == "2026-12-22"
    assert json.loads(params["feature_columns"]) == ["elo_diff", "rest_diff"]
    assert params["sha256.season/matches_clean.parquet"] == "f00d"
    assert metrics["walk_forward.mean_log_loss"] == 0.97
    assert metrics["walk_forward.mean_brier"] == 0.57
    assert metrics["walk_forward.mean_ece"] == 0.013
    assert metrics["vs_market.all.gap"] == 0.011
    assert metrics["vs_market.ENG.PL.gap"] == 0.009
    assert tags["version"] == "goals-2"
    assert tags["git_sha"] == "abc123"
    assert tags["git_dirty"] == "True"
    assert tags["paired_vs_incumbent.incumbent"] == "goals-1"


def test_season_scores_are_one_line_with_the_year_as_step(client):
    tracking.connect()
    run_id = tracking.log_run(_entry())
    history = client.get_metric_history(run_id, "folds.brier")
    assert [(m.step, m.value) for m in history] == [(2022, 0.58), (2023, 0.56)]


def test_no_file_is_left_behind(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracking.connect()
    tracking.log_run(_entry())
    assert [p.name for p in tmp_path.iterdir()] == ["mlflow.db"]


@pytest.mark.parametrize(
    "value",
    ["", "  ", f"psql 'postgresql://me:{SECRET}@host/db'", f"postgres://me:{SECRET}@host/db",
     "./mlruns"],
)
def test_an_unusable_address_is_refused_without_repeating_it(value, monkeypatch):
    """MLflow would take most of these for a folder and lose the run."""
    monkeypatch.setenv(tracking.URI_VARIABLE, value)
    with pytest.raises(tracking.TrackingError) as error:
        tracking.connect()
    assert SECRET not in str(error.value)


# --- what training does with it -------------------------------------------------

def _run_main(train, monkeypatch, *argv):
    """Run the script up to the point where training would begin."""
    class Trained(Exception):
        pass

    def assemble():
        raise Trained

    monkeypatch.setattr(train.pipeline, "assemble", assemble)
    monkeypatch.setattr("sys.argv", ["train.py", *argv])
    try:
        return train.main()
    except Trained:
        return "trained"


def test_a_gated_run_without_the_secret_stops_before_training(train, monkeypatch):
    monkeypatch.delenv(tracking.URI_VARIABLE, raising=False)
    assert _run_main(train, monkeypatch, "--gate") == 1


def test_a_run_stops_before_training_when_the_database_is_down(train, monkeypatch, client):
    import mlflow

    def down(name):
        raise ConnectionError("no route to host")

    monkeypatch.setattr(mlflow, "set_experiment", down)
    with pytest.raises(ConnectionError):
        _run_main(train, monkeypatch, "--gate")


def test_a_laptop_without_the_secret_can_still_train(train, monkeypatch):
    monkeypatch.delenv(tracking.URI_VARIABLE, raising=False)
    assert _run_main(train, monkeypatch) == "trained"


def test_a_dry_run_never_opens_the_database(train, monkeypatch, client):
    monkeypatch.setattr(tracking, "connect", lambda: pytest.fail("opened the database"))
    assert _run_main(train, monkeypatch, "--gate", "--dry-run") == "trained"


@pytest.mark.parametrize("promote", [True, False])
def test_the_gate_verdict_is_recorded_either_way(train, client, tmp_path, promote):
    tracking.connect()
    models = registry.Registry.load(tmp_path)
    models.add(_entry("goals-1"))
    models.promote("goals-1")
    train._register(models, _entry(), _decision(promote), tracked=True)

    (run,) = _runs(client)
    assert run.data.tags["gate"] == ("passed" if promote else "refused")
    assert run.data.tags["gate_reason"] == "0.02 worse than goals-1"
    saved = registry.Registry.load(tmp_path)
    assert [e.version for e in saved.entries] == ["goals-1", "goals-2"]
    assert saved.promoted.version == ("goals-2" if promote else "goals-1")
    assert live.path().exists() is promote


def test_nothing_is_registered_when_mlflow_fails(train, tmp_path, monkeypatch):
    def fail(*args):
        raise ConnectionError("lost the database")

    monkeypatch.setattr(tracking, "record", fail)
    models = registry.Registry.load(tmp_path)
    with pytest.raises(ConnectionError):
        train._register(models, _entry(), _decision(True), tracked=True)
    assert models.entries == []
    assert not (tmp_path / registry.REGISTRY_NAME).exists()
    assert not live.path().exists()
