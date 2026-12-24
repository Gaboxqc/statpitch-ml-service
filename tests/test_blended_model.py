"""The goal model's linear half: fitting, blending, storage and explanation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from statpitch.models import explain, implied_goals
from statpitch.models.goals import GoalModel
from statpitch.models.rating_glm import RatingGLM, design

SIGNALS = ("goals", "sot", "xg", "price")
FEATURES = ["rate_goals_home", "rate_goals_away", "rest_diff"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 3000
    frame = pd.DataFrame(
        {
            "season": "2020-2021",
            "competition_id": "ENG.PL",
            "rest_diff": rng.integers(-5, 6, n).astype(float),
            "congestion_diff": rng.integers(-2, 3, n).astype(float),
        }
    )
    strength = rng.normal(0, 0.35, n)
    for signal in SIGNALS:
        frame[f"rate_{signal}_home"] = 1.5 * np.exp(strength)
        frame[f"rate_{signal}_away"] = 1.2 * np.exp(-strength)
    home = pd.Series(rng.poisson(frame["rate_goals_home"]))
    away = pd.Series(rng.poisson(frame["rate_goals_away"]))
    return frame, home, away


@pytest.fixture(scope="module")
def model(data):
    frame, home, away = data
    fitted = GoalModel(feature_columns=FEATURES)
    return fitted.fit(frame, home, away, params={"n_estimators": 40}, linear=True)


def test_the_regression_recovers_rates_it_was_generated_from(data):
    frame, home, away = data
    glm = RatingGLM.fit(frame, home, away)
    predicted = np.exp(glm.log_rate(frame, "home"))
    assert np.abs(predicted / frame["rate_goals_home"] - 1).mean() < 0.05


def test_an_unmeasured_signal_means_agreement_with_goals_and_is_flagged(data):
    inputs = design(data[0].assign(rate_xg_home=np.nan), "home")
    assert (inputs[["xg_own", "xg_other"]] == 0).all().all()
    assert (inputs["xg_missing"] == 1).all()


def test_the_blend_is_the_average_of_the_two_log_rates(model, data):
    frame = data[0]
    trees = GoalModel(feature_columns=FEATURES)
    trees.__dict__.update({**model.__dict__, "linear": None})
    expected = (np.log(trees.predict(frame)[0]) + model.linear.log_rate(frame, "home")) / 2
    assert np.log(model.predict(frame)[0]) == pytest.approx(expected, abs=1e-5)


def test_saving_and_loading_changes_no_prediction(model, data, tmp_path):
    model.save(tmp_path / "goals-x")
    loaded = GoalModel.load(tmp_path / "goals-x")
    np.testing.assert_allclose(loaded.predict(data[0]), model.predict(data[0]), rtol=1e-6)


def test_an_unreadable_schema_is_refused(model, tmp_path):
    directory = tmp_path / "goals-x"
    model.save(directory)
    meta = json.loads((directory / "model.json").read_text())
    key = next(k for k in meta if "schema" in k)
    (directory / "model.json").write_text(json.dumps({**meta, key: 99}))
    with pytest.raises(ValueError):
        GoalModel.load(directory)


@pytest.mark.parametrize("side", ["home", "away"])
def test_explanations_cover_both_halves_and_still_add_up(model, data, side):
    frame = data[0].head(50)
    values = explain.shap_values(model, frame, side)
    names = explain.contribution_columns(model, side)
    assert values.shape == (50, len(names))
    assert "rating_price_own" in names
    base = explain.base_log_rates(model, frame, side, values)
    rate = model.predict(frame)[0 if side == "home" else 1]
    np.testing.assert_allclose(base + values.sum(axis=1), np.log(rate), atol=1e-5)
    # A base that wandered by row would mean the parts describe another model.
    assert np.ptp(base) < 1e-3


def test_a_price_round_trips_through_the_goal_rates_it_implies():
    rates = np.array([[2.4, 0.8], [1.3, 1.2], [0.7, 1.9]])
    home, away = implied_goals.one_x_two(rates[:, 0], rates[:, 1])
    fair = np.c_[home, 1 - home - away, away]
    np.testing.assert_allclose(implied_goals.implied_rates(fair), rates, rtol=0.01)


def test_a_price_no_goal_rates_explain_is_left_out():
    assert np.isnan(implied_goals.implied_rates(np.array([[0.01, 0.98, 0.01]]))).all()
