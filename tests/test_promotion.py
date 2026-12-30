"""Which model is live: promotion in MLflow and `models/live.json` (task 9).

MLflow writes to a temporary SQLite file, as in test_tracking.py.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from statpitch.models import live, release, tracking, versions

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
OLD, NEW = "goals-20261227-aaaa", "statpitch-20270101-bbbbbbbb"
PAGES = {version: f"https://example.test/{version}" for version in (OLD, NEW)}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry(version: str, **overrides) -> versions.Entry:
    base = dict(
        version=version, created_at="2026-12-27T00:00:00+00:00", git_sha="abc123",
        git_dirty=False, train_seasons=["2021-2022", "2022-2023"],
        validation_seasons=["2023-2024"], holdout_season="2025-2026", holdout_touched=False,
        feature_columns=["elo_diff", "rest_diff"], n_features=2, n_train_rows=1000,
        params={"max_depth": 3, "learning_rate": 0.025, "objective": "count:poisson",
                "tiny": 1e-05, "flag": True, "unset": None},
        input_checksums={"season/matches_clean.parquet": "f00d"}, linear=True,
        results_through="2026-12-22",
        metrics={"walk_forward": {"mean_log_loss": 0.97, "std_log_loss": 0.01}},
        notes="retrain.yml",
    )
    return versions.Entry(**{**base, **overrides})


def test_a_run_records_the_results_of_every_season(tmp_path, monkeypatch):
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    names = ["matches_clean.parquet", *(f"season/{y}/matches_clean.parquet" for y in (2026, 2027))]
    for name in names:
        path = tmp_path / "processed" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    checksums = _script("train")._input_checksums()
    assert sorted(checksums) == names
    assert len(set(checksums.values())) == 3


def _decision(promote: bool) -> versions.GateDecision:
    return versions.GateDecision(
        promote=promote, reason="0.02 worse", candidate=NEW, incumbent=OLD
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    import mlflow

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv(tracking.URI_VARIABLE, uri)
    monkeypatch.setenv("STATPITCH_MODELS", str(tmp_path / "models"))
    yield mlflow.MlflowClient(uri)
    mlflow.set_tracking_uri(None)


@pytest.fixture
def models(client, monkeypatch):
    """One model, live in both places. GitHub has files for it and the next one."""
    monkeypatch.setattr(release, "published", lambda: dict(PAGES))
    live.write(OLD)
    tracking.connect()
    tracking.log_run(_entry(OLD))
    tracking.move_live(OLD, PAGES[OLD])


def _promote(monkeypatch, *argv) -> int:
    monkeypatch.setattr("sys.argv", ["promote_model.py", *argv])
    return _script("promote_model").main()


def _listed(version: str):
    return [v for v in tracking.versions() if v.tags["version"] == version]


# --- a whole gated retrain ------------------------------------------------------

@pytest.fixture
def retrain(models, monkeypatch):
    """`train.py --gate` with the fitting faked. The comparison and gate are real."""
    train = _script("train")
    seasons = [f"{year}-{year + 1}" for year in range(2015, 2025)]
    frame = pd.DataFrame({"season": seasons, "result": "H"})
    recipes: list[tuple] = []

    def run(penalty: float) -> int:
        def walk_forward(frame, seasons, columns, params, *, min_train_seasons, linear, losses):
            recipes.append((columns, params, linear))
            theirs = len(recipes) > 1
            noise = np.random.default_rng(1 + theirs).normal(0, 0.01, 500)
            losses.append(pd.Series(1.0 + noise + (0 if theirs else penalty)))
            return [{"validation_season": seasons[-1], "log_loss": 1.0}]

        summary = {"mean_log_loss": 1.0, "std_log_loss": 0.01, "mean_brier": 0.6,
                   "mean_ece": 0.01, "folds": 1, "total_validation_rows": 500}
        fakes = {
            "walk_forward": walk_forward, "aggregate": lambda folds: summary,
            "market_losses": lambda *a: None, "market_comparison": lambda *a: {},
            "fit_model": lambda *a, **k: SimpleNamespace(save=lambda path: None),
            "score": lambda *a: {"log_loss": 0.9},
            "eligible_seasons": lambda *a: seasons,
        }
        for name, fake in fakes.items():
            monkeypatch.setattr(train.training, name, fake)
        monkeypatch.setattr(train.pipeline, "assemble", lambda: SimpleNamespace(
            history=frame, european=None,
            results_through=pd.Timestamp.today().normalize()))
        monkeypatch.setattr(train.european, "choose", lambda *a: (None, {
            "served": "elo_formula", "log_loss": 1.0, "formula_log_loss": 0.9,
            "improvement": -0.1, "standard_error": 0.01, "n": 800,
        }))
        monkeypatch.setattr(train.store, "load", lambda name: None)
        monkeypatch.setattr(train.fb, "feature_columns", lambda frame: ["elo_diff"])
        monkeypatch.setattr(train, "_input_checksums", lambda: {"a": "b"})
        monkeypatch.setattr(train.versions, "git_sha", lambda: ("b" * 40, False))
        monkeypatch.setattr(train.versions, "version_for", lambda sha: NEW)
        monkeypatch.setattr("sys.argv", ["train.py", "--gate"])
        return train.main()

    return SimpleNamespace(run=run, recipes=recipes)


def test_a_worse_model_is_refused_with_its_reason(retrain, client):
    before = live.path().read_bytes()
    assert retrain.run(penalty=0.05) == 0

    assert live.path().read_bytes() == before
    assert tracking.live_version() == OLD
    data = client.get_run(tracking.run_of(NEW)).data
    assert data.tags["european.served"] == "elo_formula"
    assert data.metrics["european.improvement"] == -0.1
    tags = data.tags
    assert tags["gate"] == "refused"
    assert f"log-loss improvement over {OLD}" in tags["gate_reason"]
    assert "worse by more than 1 standard error" in tags["gate_reason"]
    (listed,) = _listed(NEW)
    assert listed.tags["model_file"] == "missing"


def test_a_better_model_goes_live_in_the_file_first_and_in_mlflow_last(
    retrain, client, monkeypatch
):
    assert retrain.run(penalty=-0.05) == 0
    assert live.read().version == NEW
    assert client.get_run(tracking.run_of(NEW)).data.tags["gate"] == "passed"
    assert tracking.live_version() == OLD, "the label moved before the push"

    assert _promote(monkeypatch, "--label") == 0
    assert tracking.live_version() == NEW
    (listed,) = _listed(NEW)
    assert (listed.source, listed.tags["model_file"]) == (PAGES[NEW], "release")


def test_the_live_models_recipe_comes_from_mlflow(retrain):
    retrain.run(penalty=0)
    old = _entry(OLD)
    assert retrain.recipes[1] == (old.feature_columns, old.params, old.linear)


def test_an_entry_reads_back_as_it_was_recorded(models):
    want = _entry(OLD)
    got = tracking.live_entry()
    assert got == want
    assert [type(v) for v in got.params.values()] == [
        type(want.params[name]) for name in got.params
    ]


def test_training_does_not_start_while_the_two_disagree(retrain, caplog):
    live.write(NEW)
    assert retrain.run(penalty=0) == 1
    assert retrain.recipes == []
    assert f"live.json says {NEW} is live and MLflow says {OLD}" in caplog.text


def test_the_first_model_ever_is_promoted(client, tmp_path):
    train = _script("train")
    tracking.connect()
    train._check_live()
    assert tracking.live_entry() is None


# --- failures and reruns --------------------------------------------------------

@pytest.mark.parametrize("promote", [True, False])
@pytest.mark.parametrize("breaks", ["set_tags", "log_metrics", None])
def test_a_rerun_replaces_what_a_failed_job_left(models, client, monkeypatch, breaks, promote):
    """`None` is a job that recorded everything and then failed to push."""
    import mlflow

    def lost(*args, **kwargs):
        raise ConnectionError("lost the database")

    if breaks is None:
        tracking.record(_entry(NEW), _decision(promote))
    else:
        with monkeypatch.context() as broken:
            broken.setattr(mlflow, breaks, lost)
            with pytest.raises(ConnectionError):
                tracking.record(_entry(NEW), _decision(promote))
    assert tracking.live_version() == OLD

    tracking.record(_entry(NEW), _decision(promote))
    runs = client.search_runs([tracking.experiment_id()], f"attributes.run_name = '{NEW}'")
    assert [run.info.run_id for run in runs] == [tracking.run_of(NEW)]
    assert len(_listed(NEW)) == (0 if promote else 1)


def test_the_live_run_is_never_replaced(models):
    run = tracking.run_of(OLD)
    with pytest.raises(tracking.TrackingError, match="is live in MLflow"):
        tracking.record(_entry(OLD))
    assert tracking.run_of(OLD) == run


def test_a_model_that_was_live_before_is_never_replaced(newer):
    """Saved predictions carry its name, and GitHub has its file."""
    run = tracking.run_of(OLD)
    with pytest.raises(tracking.TrackingError, match="has a model file already"):
        tracking.record(_entry(OLD), _decision(True))
    assert tracking.run_of(OLD) == run
    assert len(_listed(OLD)) == 1


def test_nothing_goes_live_when_mlflow_fails(models, monkeypatch):
    def fail(*args):
        raise ConnectionError("lost the database")

    monkeypatch.setattr(tracking, "record", fail)
    before = live.path().read_bytes()
    with pytest.raises(ConnectionError):
        _script("train")._record(_entry(NEW), _decision(True), tracked=True)
    assert live.path().read_bytes() == before


def test_a_failed_upload_stops_the_job(models, monkeypatch):
    def fail(*args, **kwargs):
        raise release.ReleaseError("upload failed")

    _entry(NEW).save(live.path().parent / NEW)
    live.write(NEW)
    monkeypatch.setattr(release, "publish", fail)
    monkeypatch.setattr("sys.argv", ["publish_model.py"])
    with pytest.raises(release.ReleaseError):
        _script("publish_model").main()


def test_the_release_describes_the_model_from_its_own_record(models, monkeypatch):
    sent = {}
    monkeypatch.setattr(release, "publish", lambda version, notes: sent.update({version: notes}))
    _entry(NEW).save(live.path().parent / NEW)
    live.write(NEW)
    monkeypatch.setattr("sys.argv", ["publish_model.py"])
    assert _script("publish_model").main() == 0
    assert "1000 rows, 2 features" in sent[NEW]
    assert "0.9700 ± 0.0100" in sent[NEW]
    assert '"season/matches_clean.parquet": "f00d"' in sent[NEW]


def test_a_model_without_its_record_is_not_published(models, monkeypatch):
    monkeypatch.setattr(release, "published", lambda: {})
    monkeypatch.setattr(release, "publish", lambda *a, **k: pytest.fail("uploaded"))
    (live.path().parent / OLD).mkdir()
    monkeypatch.setattr("sys.argv", ["publish_model.py"])
    assert _script("publish_model").main() == 1


def test_nothing_is_uploaded_after_a_refusal(models, monkeypatch):
    monkeypatch.setattr(release, "publish", lambda *a, **k: pytest.fail("uploaded"))
    monkeypatch.setattr("sys.argv", ["publish_model.py"])
    assert _script("publish_model").main() == 0


# --- promoting by hand ----------------------------------------------------------

@pytest.fixture
def newer(models):
    """A second model has been promoted since."""
    tracking.record(_entry(NEW), _decision(True))
    live.write(NEW)
    tracking.move_live(NEW, PAGES[NEW])


def test_going_back_to_an_earlier_model(newer, client, monkeypatch):
    assert _promote(monkeypatch, OLD) == 0
    assert live.read().version == OLD
    assert tracking.live_version() == NEW, "the label moved before the push"

    assert _promote(monkeypatch, "--label") == 0
    assert tracking.live_version() == OLD
    assert client.get_registered_model(tracking.MODEL).aliases.keys() == {tracking.LIVE}


def test_it_repairs_a_label_left_behind(newer, monkeypatch):
    tracking.move_live(OLD, PAGES[OLD])
    before = live.path().read_bytes()
    assert _promote(monkeypatch, NEW) == 0
    assert live.path().read_bytes() == before
    assert _promote(monkeypatch, "--label") == 0
    assert tracking.live_version() == NEW


@pytest.mark.parametrize(
    ("why", "message"),
    [("unknown", "has no model file"), ("no file", "has no model file"),
     ("no run", "0 finished runs")],
)
def test_a_model_that_could_not_work_is_refused(newer, client, monkeypatch, caplog, why, message):
    before = live.path().read_bytes()
    if why == "no file":
        monkeypatch.setattr(release, "published", lambda: {NEW: PAGES[NEW]})
    if why == "no run":
        client.delete_run(tracking.run_of(OLD))
    assert _promote(monkeypatch, "goals-typo" if why == "unknown" else OLD) == 1
    assert message in caplog.text
    assert live.path().read_bytes() == before


# --- the daily predictions ------------------------------------------------------

def test_daily_predictions_run_with_the_database_unreachable(tmp_path, monkeypatch):
    """MLflow cannot even be imported here, and its address leads nowhere."""
    monkeypatch.setitem(sys.modules, "mlflow", None)
    monkeypatch.setenv(tracking.URI_VARIABLE, "postgresql://nobody@127.0.0.1:1/none")
    monkeypatch.setenv("STATPITCH_MODELS", str(tmp_path / "models"))
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path / "data"))
    live.write(NEW)
    (live.path().parent / NEW).mkdir()
    (live.path().parent / NEW / "model.json").write_text("{}")

    day = pd.Timestamp("2027-01-02")
    pd.DataFrame({
        "fixture_id": ["f1"], "competition_id": ["ENG.PL"], "season": ["2026-2027"],
        "date": [day], "home_team": ["Arsenal"], "away_team": ["Chelsea"],
    }).to_parquet(processed / "fixtures.parquet")
    row = pd.DataFrame({
        "match_id": ["f1"], "competition_id": ["ENG.PL"], "season": ["2026-2027"],
        "date": [day], "home_elo": [1900.0], "away_elo": [1800.0],
    })

    precompute = _script("precompute_predictions")
    asked = []
    model = SimpleNamespace(
        feature_columns=["home_elo", "away_elo"], linear=None, european=None, rho={},
        predict=lambda rows: (np.array([1.6]), np.array([1.1])),
        predict_one_x_two=lambda rows: np.array([[0.5, 0.25, 0.25]]),
    )
    monkeypatch.setattr(precompute.GoalModel, "load", lambda path: asked.append(path) or model)
    monkeypatch.setattr(precompute.pipeline, "assemble", lambda fixtures: SimpleNamespace(
        history=row, upcoming=row, european_upcoming=row, results_through=day))
    monkeypatch.setattr(precompute.explain, "explanations_frame",
                        lambda model, rows, ids: pd.DataFrame({"fixture_id": ids}))
    monkeypatch.setattr(precompute, "_reasons", lambda model, assembled, rows, uefa:
                        pd.DataFrame({"fixture_id": rows["match_id"]}))
    monkeypatch.setattr("sys.argv", ["precompute_predictions.py"])
    assert precompute.main() == 0
    assert asked == [live.path().parent / NEW]
    written = pd.read_parquet(processed / "predictions.parquet")
    assert list(written["model_version"]) == [NEW]
    reasons = pd.read_parquet(processed / "reasons.parquet")
    assert reasons.to_dict("records") == [{"fixture_id": "f1", "model_version": NEW}]


@pytest.mark.parametrize("content", [None, "", "{}", "[]", '{"version": "", "promoted_at": ""}'])
def test_predictions_never_guess_a_model(tmp_path, monkeypatch, content):
    monkeypatch.setenv("STATPITCH_MODELS", str(tmp_path))
    (tmp_path / "goals-20261227-aaaa").mkdir()
    if content is not None:
        live.path().write_text(content)
    with pytest.raises(SystemExit, match=r"live\.json"):
        _script("precompute_predictions")._select_artifact(None)


def test_a_broken_file_can_be_repaired_and_a_repeat_keeps_the_date(tmp_path, monkeypatch):
    monkeypatch.setenv("STATPITCH_MODELS", str(tmp_path))
    live.path().write_text("{")
    first = live.write(OLD)
    live.path().write_text(json.dumps({"version": OLD, "promoted_at": "2026-12-27"}))
    assert live.write(OLD).promoted_at == "2026-12-27" != first.promoted_at


# --- the repository -------------------------------------------------------------

def test_nothing_refers_to_the_old_registry():
    """`git add` fails on a missing file, so one leftover name would stop a job."""
    folders = [WORKFLOWS, ROOT / "scripts", ROOT / "src", ROOT / "ops"]
    files = [f for folder in folders for f in folder.rglob("*") if f.suffix in
             {".py", ".yml", ".mjs", ".toml"}]
    assert len(files) > 50
    found = [str(f.relative_to(ROOT)) for f in files
             if re.search(r"registry\.json|move_registry", f.read_text(encoding="utf-8"))]
    assert found == []


def test_new_versions_are_called_statpitch():
    day = datetime(2027, 1, 1, tzinfo=UTC)
    assert versions.version_for("0123456789", now=day) == "statpitch-20270101-01234567"


def test_model_files_of_both_names_stay_out_of_git():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"models/goals-*/", "models/statpitch-*/"} <= set(ignored)


@pytest.mark.parametrize("name", ["retrain.yml", "promote-model.yml"])
def test_the_label_moves_only_after_the_push(name):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    assert "models/live.json" in text
    assert text.index("git push") < text.index("promote_model.py --label")
    assert "||" not in text.split("- name: Commit")[0], "a failed step would go unnoticed"
    assert re.search(r"group: model\n  cancel-in-progress: false", text)
    # A rerun must see the live.json the first attempt pushed.
    assert "ref: ${{ github.ref_name }}" in text


def test_the_typed_version_cannot_run_as_a_command():
    text = (WORKFLOWS / "promote-model.yml").read_text(encoding="utf-8")
    assert re.findall(r".*inputs\.version.*", text) == ["          VERSION: ${{ inputs.version }}"]

