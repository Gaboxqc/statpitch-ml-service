"""The model for UEFA matches, and the rule that decides whether it is served."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statpitch.data import club_elo as ce
from statpitch.features import pipeline
from statpitch.models import european as eu
from statpitch.models import training
from statpitch.models.european import EuropeanModel
from statpitch.models.goals import GoalModel
from statpitch.models.rating_glm import RatingGLM
from statpitch.models.ratings import RatingBook
from statpitch.models.snapshot import MIN_MATCHES, RatingSnapshot
from statpitch.serving import predictor as serving
from statpitch.serving.predictor import Artifacts, Predictor

ROOT = Path(__file__).resolve().parents[1]
UNRATED = 1550.0
SEASONS = ["2018-2019", "2019-2020", "2020-2021", "2021-2022", "2022-2023"]


def _rows(**changes) -> pd.DataFrame:
    row = {
        "match_id": "m1", "season": "2022-2023", "stage": "league_phase",
        "home_start_elo": 1800.0, "away_start_elo": 1600.0,
        "rate_goals_sup": 0.5, "rate_price_sup": 0.2,
        "neutral_venue": False, "table_phase": True,
    }
    return pd.DataFrame([{**row, **changes}])


@pytest.fixture(scope="module")
def model() -> EuropeanModel:
    venue = {"home": 0.25, "away": 0.0}
    return EuropeanModel(
        kind=eu.FITTED,
        base={"home": 0.2, "away": 0.2},
        venue={eu.TABLE: venue, eu.KNOCKOUT: venue},
        coefficients={"elo": 0.4, "goals": 0.3, "price": 0.1},
        unrated_elo=UNRATED,
    )


@pytest.fixture(scope="module")
def played() -> pd.DataFrame:
    """Five seasons in which our own ratings know what Elo does not."""
    rng = np.random.default_rng(5)
    n = 300 * len(SEASONS)
    elo = rng.normal(0, 100, n)
    goals = rng.normal(0, 0.8, n)
    strength = 0.4 * elo / 400 + 0.6 * goals
    home = rng.poisson(np.exp(0.45 + strength))
    away = rng.poisson(np.exp(0.2 - strength))
    return pd.DataFrame({
        "match_id": [f"m{i}" for i in range(n)],
        "season": np.repeat(SEASONS, 300),
        "competition_id": np.tile(["UEFA.UCL", "UEFA.UECL"], n // 2),
        "stage": "league_phase",
        "home_start_elo": 1600 + elo, "away_start_elo": 1600.0,
        "rate_goals_sup": goals, "rate_price_sup": np.nan,
        "neutral_venue": False, "table_phase": True,
        "home_goals": home, "away_goals": away,
        "result": np.where(home > away, "H", np.where(home == away, "D", "A")),
    })


# --- the arithmetic -----------------------------------------------------------

def test_a_prediction_worked_out_by_hand(model):
    """Elo 200 points apart is 0.5 of the scale: 0.4*0.5 + 0.3*0.5 + 0.1*0.2 = 0.37."""
    home, away = model.predict(_rows())
    assert home[0] == pytest.approx(math.exp(0.2 + 0.25 + 0.37))
    assert away[0] == pytest.approx(math.exp(0.2 - 0.37))


def test_a_neutral_ground_has_no_home_side(model):
    even = {"home_start_elo": 1700.0, "away_start_elo": 1700.0,
            "rate_goals_sup": 0.0, "rate_price_sup": 0.0}
    home, away = model.predict(_rows(neutral_venue=True, **even))
    assert home[0] == away[0]


def test_a_club_without_a_rating_gets_the_level_of_unrated_clubs(model):
    missing = model.predict(_rows(away_start_elo=np.nan))
    assert missing == model.predict(_rows(away_start_elo=UNRATED))


def test_a_signal_nobody_measured_changes_nothing(model):
    unmeasured = _rows(rate_price_sup=np.nan)
    assert model.predict(unmeasured) == model.predict(_rows(rate_price_sup=0.0))
    assert "rate_price_sup" not in set(model.explanations_frame(unmeasured)["feature"])


@pytest.mark.parametrize("stage", ["league_phase", "semi_final", "final"])
def test_the_formula_is_the_one_the_api_uses(stage):
    """One formula in two places drifts unless something compares them."""
    engine = Predictor(Artifacts(elo={"Strong": 1800.0, "Weak": 1600.0}))
    api = engine.predict("UEFA.UCL", "Strong", "Weak", stage=stage, season="2026-2027")
    formula = EuropeanModel.formula(UNRATED).predict_one_x_two(
        _rows(neutral_venue=stage == "final", table_phase=stage == "league_phase")
    )
    assert formula[0] == pytest.approx(api.one_x_two)


def test_an_explanation_adds_up_to_the_prediction(model):
    rows = _rows()
    explained = model.explanations_frame(rows)
    for side, rate in zip(("home", "away"), model.predict(rows), strict=True):
        parts = explained[explained["side"] == side]
        assert parts["value"].sum() + parts["base_log_rate"].iloc[0] == pytest.approx(
            math.log(rate[0])
        )
    elo = explained[(explained["feature"] == "elo_diff") & (explained["side"] == "home")]
    assert elo["feature_value"].item() == pytest.approx(200.0)


# --- the promotion rule -------------------------------------------------------

def test_a_better_model_is_served(played):
    chosen, report = eu.choose(played, SEASONS, UNRATED)
    assert chosen.kind == report["served"] == eu.FITTED
    assert report["log_loss"] < report["formula_log_loss"]
    assert report["seasons"] == SEASONS[-3:]
    assert report["n"] == 900


def test_a_worse_model_gives_way_to_the_formula(played, monkeypatch):
    backwards = EuropeanModel(
        kind=eu.FITTED,
        base={"home": 0.2, "away": 0.2},
        venue=dict.fromkeys((eu.TABLE, eu.KNOCKOUT), {"home": 0.0, "away": 0.0}),
        coefficients={"elo": -1.0, "goals": -1.0, "price": 0.0},
        unrated_elo=UNRATED,
    )
    monkeypatch.setattr(EuropeanModel, "fit", classmethod(lambda cls, *_: backwards))
    chosen, report = eu.choose(played, SEASONS, UNRATED)
    assert chosen == EuropeanModel.formula(UNRATED)
    assert report["served"] == eu.FORMULA
    assert report["improvement"] < 0


def test_the_reserved_season_is_neither_learned_from_nor_scored(played):
    reserved = played[played["season"] == SEASONS[-1]].assign(
        season="2025-2026", home_goals=9, away_goals=0, result="H"
    )
    seasons = training.eligible_seasons(
        pd.concat([played, reserved]), holdout="2025-2026"
    )
    assert seasons == SEASONS
    assert eu.choose(pd.concat([played, reserved]), seasons, UNRATED) == eu.choose(
        played, seasons, UNRATED
    )


def test_a_season_is_predicted_from_earlier_ones_only(played):
    changed = played.copy()
    last = changed["season"] == SEASONS[-1]
    changed.loc[last, ["home_goals", "away_goals"]] = [0, 9]
    changed.loc[last, "result"] = "A"
    before, after = (
        eu.walk_forward(rows, SEASONS[1:], UNRATED).set_index("match_id")[eu.FITTED]
        for rows in (played, changed)
    )
    earlier = played.loc[~last & (played["season"] > SEASONS[0]), "match_id"]
    pd.testing.assert_series_equal(before[earlier], after[earlier])


def test_qualifying_rounds_are_left_out(played):
    noise = played.assign(stage="qualifying", home_goals=9, away_goals=0, result="H")
    assert eu.choose(pd.concat([played, noise]), SEASONS, UNRATED) == eu.choose(
        played, SEASONS, UNRATED
    )


def test_nothing_to_compare_is_not_a_choice():
    empty = pd.DataFrame(columns=["season", "stage"])
    assert eu.choose(empty, SEASONS, UNRATED) is None


# --- the ratings it reads -----------------------------------------------------

def _elo(*rows) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["clubelo_name", "valid_from", "elo"])
    return table.assign(valid_from=pd.to_datetime(table["valid_from"]))


def _match(date: str) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    features = pd.DataFrame({
        "match_id": ["m1", "l1"], "competition_id": ["UEFA.UCL", "ENG.PL"],
        "season": "2026-2027", "date": pd.to_datetime([date, date]),
        "home_team": "Arsenal", "away_team": "Shakhtar",
        "rate_goals_sup": 0.1, "rate_price_sup": np.nan,
    })
    details = pd.DataFrame({
        "match_id": ["m1"], "stage": "league_phase", "format": "swiss_league_phase",
        "neutral_venue": False,
    })
    return features, [details]


def test_ratings_are_those_from_the_start_of_the_season():
    table = _elo(
        ("Arsenal", "2026-08-20", 2000.0), ("Arsenal", "2026-10-01", 2050.0),
        ("Shakhtar", "2026-08-20", 1580.0),
    )
    rows = pipeline.european_rows(*_match("2027-01-20"), table)
    assert list(rows["match_id"]) == ["m1"]
    assert rows["home_start_elo"].item() == 2000.0
    assert rows["table_phase"].item()


def test_a_match_before_september_sees_no_later_rating():
    table = _elo(("Arsenal", "2026-08-01", 1990.0), ("Arsenal", "2026-08-25", 2000.0))
    rows = pipeline.european_rows(*_match("2026-08-20"), table)
    assert rows["home_start_elo"].item() == 1990.0


def test_a_rating_that_jumped_without_reason_is_unknown_for_a_year():
    """Shakhtar, July 2026: 327 points gone without a match."""
    table = _elo(
        ("Arsenal", "2026-08-20", 2000.0),
        ("Shakhtar", "2026-05-22", 1584.6), ("Shakhtar", "2026-07-03", 1257.3),
        ("Shakhtar", "2027-08-20", 1300.0),
    )
    rows = pipeline.european_rows(*_match("2027-01-20"), table)
    assert math.isnan(rows["away_start_elo"].item())
    next_season = pd.Timestamp("2027-09-01")
    assert ce.season_start_ratings(table, [("Shakhtar", next_season)]) == {
        ("Shakhtar", next_season): 1300.0
    }


def test_the_api_does_not_show_that_rating_either():
    table = _elo(
        ("Arsenal", "2026-08-20", 2000.0),
        ("Shakhtar", "2026-05-22", 1584.6), ("Shakhtar", "2026-07-03", 1257.3),
    )
    assert serving._latest_ratings(table) == {"Arsenal": 2000.0}


# --- storage and serving ------------------------------------------------------

@pytest.fixture
def snapshot(model) -> RatingSnapshot:
    book = RatingBook()
    for _ in range(MIN_MATCHES):
        book.update("UEFA.UCL", "Strong", "Weak", "2026-2027", {"goals": (3, 0)})
    unit = {"goals_own": 1.0}
    return RatingSnapshot(
        book=book,
        glm=RatingGLM({"home": 0.0, "away": 0.0}, {"home": unit, "away": unit}),
        season="2026-2027", model_version="statpitch-test", results_through="2026-12-20",
        aliases={"Strong FC": "Strong"},
        european=model, start_elo={"Strong": 1800.0, "Weak": 1600.0},
    )


def test_the_api_and_the_match_list_agree(snapshot, model, tmp_path):
    snapshot.save(tmp_path / "s.json")
    engine = Predictor(Artifacts(snapshot=RatingSnapshot.load(tmp_path / "s.json")))
    answer = engine.predict(
        "UEFA.UCL", "Strong FC", "Weak", stage="league_phase", season="2026-2027"
    )
    listed = _rows(
        **snapshot.book.features("UEFA.UCL", "Strong", "Weak", "2026-2027")
    )
    assert answer.one_x_two == pytest.approx(model.predict_one_x_two(listed)[0], abs=1e-4)
    assert answer.source == "rating_model"
    assert answer.source_version == "statpitch-test"


def test_the_second_leg_uses_the_same_model(snapshot):
    """At even strength over two legs, neither club may be favoured."""
    snapshot.start_elo = {}
    snapshot.book = RatingBook()
    tie = Predictor(Artifacts(snapshot=snapshot)).predict(
        "UEFA.UCL", "One", "Two", stage="round_of_16", season="2026-2027"
    ).tie
    snapshot.european = EuropeanModel.formula(UNRATED)
    formula = Predictor(Artifacts(snapshot=snapshot)).predict(
        "UEFA.UCL", "One", "Two", stage="round_of_16", season="2026-2027"
    ).tie
    assert tie.home_in_regulation == pytest.approx(tie.away_in_regulation, abs=1e-9)
    assert tie != formula


def test_a_live_model_without_a_european_one_keeps_the_formula(snapshot):
    snapshot.european = None
    answer = Predictor(Artifacts(snapshot=snapshot)).predict(
        "UEFA.UCL", "Strong", "Weak", stage="league_phase", season="2026-2027"
    )
    assert answer.source == "elo-poisson"


@pytest.fixture(scope="module")
def league_model() -> tuple[GoalModel, pd.DataFrame]:
    rng = np.random.default_rng(1)
    n = 600
    frame = pd.DataFrame({
        "match_id": [f"r{i}" for i in range(n)],
        "season": "2020-2021",
        "competition_id": np.where(np.arange(n) % 2, "UEFA.UCL", "ENG.PL"),
        "strength": rng.normal(0, 1, n),
    })
    home = pd.Series(rng.poisson(np.exp(0.3 + 0.3 * frame["strength"])))
    away = pd.Series(rng.poisson(np.exp(0.2 - 0.3 * frame["strength"])))
    fitted = GoalModel(feature_columns=["strength"], rho={"UEFA.UCL": 0.05, "ENG.PL": 0.03})
    return fitted.fit(frame, home, away, params={"n_estimators": 20}), frame.head(6)


def test_it_travels_in_the_league_models_artifact(league_model, model, tmp_path):
    league = league_model[0]
    league.european = model
    league.save(tmp_path)
    assert GoalModel.load(tmp_path).european == model

    sidecar = tmp_path / "model.json"
    old = json.loads(sidecar.read_text())
    del old["european"]
    sidecar.write_text(json.dumps(old))
    assert GoalModel.load(tmp_path).european is None


def test_the_match_list_changes_uefa_matches_only(league_model, model):
    spec = importlib.util.spec_from_file_location(
        "precompute_predictions", ROOT / "scripts" / "precompute_predictions.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    league, rows = league_model
    is_uefa = (rows["competition_id"] == "UEFA.UCL").to_numpy()
    uefa = pd.concat([_rows(match_id=i) for i in rows.loc[is_uefa, "match_id"][::-1]])

    league.european = None
    before = script._predict(league, rows, uefa)
    league.european = model
    after = script._predict(league, rows, uefa)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[~is_uefa], new[~is_uefa])
    np.testing.assert_allclose(after[0][is_uefa], model.predict(_rows())[0][0])
    np.testing.assert_allclose(after[3][is_uefa], model.predict_one_x_two(_rows()).repeat(3, 0))
    assert (after[2][is_uefa] == 0).all()
