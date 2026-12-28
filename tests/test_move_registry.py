"""The registry's versions copied into MLflow (task 8)."""

from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from statpitch.models import registry, release, tracking

OLD, REFUSED, LIVE = "goals-20260813-aaaa", "goals-20261201-bbbb", "goals-20261227-cccc"


@pytest.fixture
def move():
    path = Path(__file__).resolve().parents[1] / "scripts" / "move_registry.py"
    spec = importlib.util.spec_from_file_location("move_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def client(tmp_path, monkeypatch):
    import mlflow

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv(tracking.URI_VARIABLE, uri)
    yield mlflow.MlflowClient(uri)
    mlflow.set_tracking_uri(None)


def _entry(version: str, created_at: str) -> registry.Entry:
    return registry.Entry(
        version=version, created_at=created_at, git_sha="abc123", git_dirty=False,
        train_seasons=["2021-2022", "2022-2023"],
        validation_seasons=["2022-2023", "2023-2024"],
        holdout_season="2025-2026", holdout_touched=False,
        feature_columns=["elo_diff", "rest_diff"], n_features=2, n_train_rows=1000,
        params={"max_depth": 3, "learning_rate": 0.025},
        input_checksums={"season/matches_clean.parquet": "f00d"},
        metrics={
            # Needs all 17 digits, so a rounded copy would differ.
            "walk_forward": {"mean_log_loss": 0.9966116171560208},
            "model_card_window": {"seasons": ["2022-2023", "2023-2024"], "log_loss": 0.98},
            "folds": [
                {"validation_season": "2022-2023", "log_loss": 0.99, "counted": True},
                {"validation_season": "2023-2024", "log_loss": 0.97, "counted": True},
            ],
        },
        notes="gate: within 1 SD",
    )


@pytest.fixture
def models(tmp_path, monkeypatch, move, client):
    """Three versions. As on GitHub, training itself recorded the live one."""
    stored = registry.Registry.load(tmp_path / "models")
    stored.add(_entry(OLD, "2026-08-13T11:09:49+00:00"))
    stored.add(_entry(REFUSED, "2026-12-01T20:14:56+00:00"))
    stored.add(_entry(LIVE, "2026-12-27T22:56:46+00:00"))
    stored.promote(LIVE)
    stored.save()
    monkeypatch.setattr(move.paths, "models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(release, "published", lambda: {LIVE: "https://example.test/live"})
    tracking.connect()
    tracking.log_run(stored.get(LIVE))
    return stored


def _runs(client):
    return {
        run.data.tags["version"]: run
        for run in client.search_runs([tracking.experiment_id()])
    }


def _versions(client):
    found = client.search_model_versions(f"name = '{tracking.MODEL}'")
    return sorted(found, key=lambda listed: int(listed.version))


def _live(client):
    return client.get_model_version_by_alias(tracking.MODEL, tracking.LIVE).tags["version"]


def test_every_version_is_copied_listed_and_one_is_live(move, client, models):
    before = models.path.read_bytes()
    trained = _runs(client)[LIVE].info.run_id
    assert move.main() == 0

    runs, listed = _runs(client), _versions(client)
    assert [v.tags["version"] for v in listed] == [OLD, REFUSED, LIVE]
    assert [v.run_id for v in listed] == [runs[v].info.run_id for v in (OLD, REFUSED, LIVE)]
    assert runs[LIVE].info.run_id == trained
    assert tracking.COPIED not in runs[LIVE].data.tags
    assert runs[OLD].data.metrics["walk_forward.mean_log_loss"] == 0.9966116171560208
    assert _live(client) == LIVE
    assert models.path.read_bytes() == before


def test_a_copy_keeps_the_date_the_model_was_trained(move, client, models):
    move.main()
    info = _runs(client)[OLD].info
    trained = datetime.fromisoformat("2026-08-13T11:09:49+00:00").timestamp() * 1000
    assert (info.start_time, info.end_time, info.status) == (trained, trained, "FINISHED")


def test_a_version_without_a_model_file_says_so(move, client, models):
    move.main()
    old, _, live = _versions(client)
    assert (old.source, old.tags["model_file"]) == (tracking.NO_FILE, "missing")
    assert (live.source, live.tags["model_file"]) == ("https://example.test/live", "release")


def test_a_second_run_adds_nothing(move, client, models):
    move.main()
    before = {version: run.info.run_id for version, run in _runs(client).items()}
    assert move.main() == 0
    assert {version: run.info.run_id for version, run in _runs(client).items()} == before
    assert len(client.search_runs([tracking.experiment_id()])) == 3
    assert len(_versions(client)) == 3


def test_running_it_after_a_retrain_moves_the_label(move, client, models):
    move.main()
    models.add(_entry("goals-20270101-dddd", "2027-01-01T03:05:00+00:00"))
    models.promote("goals-20270101-dddd")
    models.save()
    assert move.main() == 0
    assert _live(client) == "goals-20270101-dddd"
    assert len(_versions(client)) == 4


@pytest.mark.parametrize("breaks", ["set_tags", "log_metrics"])
def test_a_copy_that_was_cut_off_is_replaced(move, client, models, monkeypatch, breaks):
    """`set_tags` fails before the run even knows its version."""
    import mlflow

    def lost(*args, **kwargs):
        raise ConnectionError("lost the database")

    with monkeypatch.context() as broken:
        broken.setattr(mlflow, breaks, lost)
        with pytest.raises(ConnectionError):
            move.main()
    assert len(client.search_runs([tracking.experiment_id()])) == 2

    assert move.main() == 0
    assert len(client.search_runs([tracking.experiment_id()])) == 3


def test_an_unfinished_run_from_training_is_left_alone(move, client, models):
    run = client.create_run(tracking.experiment_id(), run_name=OLD, tags={"version": OLD})
    assert move.main() == 0
    assert client.get_run(run.info.run_id).info.lifecycle_stage == "active"


def test_two_finished_runs_of_one_version_stop_it(move, client, models, caplog):
    tracking.log_run(models.get(LIVE))
    assert move.main() == 1
    assert f"{LIVE} has 2 finished runs" in caplog.text


# --- the check ------------------------------------------------------------------

@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("walk_forward.mean_log_loss",
         lambda c, run: c.log_metric(run, "walk_forward.mean_log_loss", 0.99661161715602)),
        ("folds.log_loss", lambda c, run: c.log_metric(run, "folds.log_loss", 0.99, step=2024)),
        ("model_card_window.seasons",
         lambda c, run: c.set_tag(run, "model_card_window.seasons", "[]")),
        ("notes", lambda c, run: c.set_tag(run, "notes", "")),
    ],
)
def test_one_changed_value_fails_it(move, client, models, caplog, name, change):
    move.main()
    change(client, _runs(client)[OLD].info.run_id)
    assert move.main() == 1
    assert f"{OLD}: {name} is" in caplog.text


def test_a_value_the_copy_left_out_fails_it(move, client, models, caplog, monkeypatch):
    kept = tracking._settings
    monkeypatch.setattr(
        tracking, "_settings",
        lambda entry: {k: v for k, v in kept(entry).items() if k != "max_depth"},
    )
    assert move.main() == 1
    assert f"{OLD}: max_depth is None" in caplog.text


def test_the_wrong_live_version_fails_it(move, client, models):
    move.main()
    client.set_registered_model_alias(tracking.MODEL, tracking.LIVE, "1")
    _, problems = move.check(client, models.entries)
    assert problems == [f"live is ['{OLD}'] in MLflow and ['{LIVE}'] in the registry"]


def test_a_version_missing_from_the_list_fails_it(move, client, models):
    move.main()
    client.delete_model_version(tracking.MODEL, "2")
    _, problems = move.check(client, models.entries)
    assert problems == [f"{REFUSED}: listed 0 times instead of once"]


def test_nothing_is_written_when_github_cannot_be_asked(move, client, models, monkeypatch):
    def fail():
        raise release.ReleaseError("no login")

    monkeypatch.setattr(release, "published", fail)
    assert move.main() == 1
    assert list(_runs(client)) == [LIVE]
