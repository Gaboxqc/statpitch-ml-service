"""The facts a written explanation may use (R6).

A wrong reason is worse here than in a chart: it becomes a sentence about two clubs.
So these check the direction of a reason and that the reasons add up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statpitch.models import match_facts as mf
from statpitch.models import reasons as why
from statpitch.models import training
from statpitch.models.european import EuropeanModel
from statpitch.models.goals import GoalModel

FEATURES = ["rate_goals_home", "rate_goals_away", "rate_price_sup", "rest_diff"]


@pytest.fixture(scope="module")
def played() -> pd.DataFrame:
    """Two leagues in which home clubs have the better numbers, as in real ones."""
    rng = np.random.default_rng(11)
    n = 1200
    home, away = np.exp(rng.normal(0.4, 0.3, n)), np.exp(rng.normal(0.1, 0.3, n))
    return pd.DataFrame({
        "season": rng.choice(["2022-2023", "2023-2024", "2024-2025"], n),
        "competition_id": rng.choice(["ENG.PL", "GER.BUNDESLIGA"], n),
        "rate_goals_home": home,
        "rate_goals_away": away,
        "rate_price_sup": np.log(home / away) + rng.normal(0, 0.1, n),
        "rest_diff": rng.normal(0, 2, n),
        "home_goals": rng.poisson(home),
        "away_goals": rng.poisson(away),
    }).assign(result=lambda d: np.select(
        [d.home_goals > d.away_goals, d.home_goals == d.away_goals], ["H", "D"], "A"
    ))


@pytest.fixture(scope="module")
def model(played):
    return training.fit_model(played, FEATURES)


def _prediction(**changes) -> dict:
    return {
        "fixture_id": "ENG.PL|2026-2027|Arsenal FC|Leeds United FC",
        "competition_id": "ENG.PL",
        "home_team": "Arsenal FC", "away_team": "Leeds United FC",
        "prob_home": 0.62, "prob_draw": 0.21, "prob_away": 0.17,
        "lambda_home": 2.04, "lambda_away": 0.96,
    } | changes


# --- the reasons ----------------------------------------------------------


def test_the_reasons_add_up_to_the_prediction(model, played):
    parts = why.differences(model, played)
    home, away = model.predict(played)
    np.testing.assert_allclose(parts.sum(axis=1), np.log(home / away), atol=1e-9)

    typical = why.typical_differences(model, played)
    centred = why.centre(parts, played["competition_id"], typical)
    np.testing.assert_allclose(centred.sum(axis=1), np.log(home / away), atol=1e-9)


def test_an_ordinary_match_has_home_advantage_as_its_only_reason():
    """The home side's usual lead in goals is not a reason to call it better."""
    typical = pd.DataFrame({"goals": [0.15], mf.HOME_ADVANTAGE: [0.05]}, index=["ENG.PL"])
    ordinary = typical.reset_index(drop=True)
    centred = why.centre(ordinary, pd.Series(["ENG.PL"]), typical).iloc[0]
    assert mf.reasons(centred.to_dict()) == (
        mf.Reason(mf.HOME_ADVANTAGE, "home", pytest.approx(0.20)),
    )


@pytest.mark.parametrize(("better", "worse"), [("home", "away"), ("away", "home")])
def test_a_goals_reason_favours_the_club_with_the_better_record(model, played, better, worse):
    match = pd.DataFrame([{
        "competition_id": "ENG.PL", "rest_diff": 0.0, "rate_price_sup": 0.15,
        f"rate_goals_{better}": 2.6, f"rate_goals_{worse}": 0.8,
    }])
    centred = why.centre(
        why.differences(model, match), match["competition_id"],
        why.typical_differences(model, played),
    ).iloc[0]
    goals = next(r for r in mf.reasons(centred.to_dict()) if r.signal == "goals")
    assert goals.favours == better


def test_swapping_the_clubs_turns_every_reason_around():
    parts = {"goals": 0.40, "odds": -0.12, "rest": 0.01}
    mirrored = mf.reasons({signal: -value for signal, value in parts.items()})
    assert [(r.signal, r.favours) for r in mf.reasons(parts)] == [
        ("goals", "home"), ("odds", "away"),
    ]
    assert [(r.signal, r.favours) for r in mirrored] == [
        ("goals", "away"), ("odds", "home"),
    ]


def test_reasons_are_the_strongest_few_and_never_unnamed():
    parts = {
        "rest": 0.06, "odds": -0.30, "goals": 0.20, "elo": 0.10,
        "shots": 0.049, mf.OTHER: 5.0, "xg": float("nan"),
    }
    assert [r.signal for r in mf.reasons(parts)] == ["odds", "goals", "elo"]


def test_home_advantage_never_favours_the_visitors():
    assert mf.reasons({mf.HOME_ADVANTAGE: -0.2, "goals": 0.1}) == (
        mf.Reason("goals", "home", 0.1),
    )


# --- the website's bars -----------------------------------------------------


@pytest.mark.parametrize("neutral_venue", [False, True])
def test_the_bars_add_up_and_agree_with_the_text(model, played, neutral_venue):
    parts = why.centre(
        why.differences(model, played), played["competition_id"],
        why.typical_differences(model, played),
    ).head(200)
    home, away = model.predict(played.head(200))
    for row, ratio in zip(parts.to_dict("records"), np.log(home / away), strict=True):
        bars = mf.breakdown(row, neutral_venue=neutral_venue)
        total = sum(b.strength if b.favours == "home" else -b.strength for b in bars)
        # What is left out altogether is an "everything else" of less than 1%.
        assert total == pytest.approx(ratio, abs=mf.MIN_DRAWN)

        facts = mf.match_facts(_prediction(), row, neutral_venue=neutral_venue)
        named = [b for b in bars if b.signal != mf.OTHER]
        assert facts.reasons == tuple(named[:len(facts.reasons)])


@pytest.mark.parametrize(("value", "neutral_venue"), [(0.2, True), (-0.2, False)])
def test_home_advantage_that_cannot_be_said_is_part_of_everything_else(value, neutral_venue):
    bars = mf.breakdown(
        {mf.HOME_ADVANTAGE: value, "goals": 0.1, "rest": 0.004, mf.OTHER: 0.02},
        neutral_venue=neutral_venue,
    )
    assert bars == (
        mf.Reason("goals", "home", 0.1),
        mf.Reason(mf.OTHER, "home" if value > 0 else "away", pytest.approx(abs(value + 0.024))),
    )


def test_everything_else_is_last_and_a_new_signal_belongs_to_it():
    bars = mf.breakdown({"goals": 0.1, "weather": -0.5, "odds": -0.3}, neutral_venue=False)
    assert [b.signal for b in bars] == ["odds", "goals", mf.OTHER]


@pytest.mark.parametrize("parts", [{}, {"goals": 0.3, "odds": float("nan")}])
def test_missing_numbers_give_no_bars(parts):
    """With one part unknown the others would claim to be the whole."""
    assert mf.breakdown(parts, neutral_venue=False) == ()


# --- what is typical --------------------------------------------------------


def test_a_domestic_cup_gets_the_average_league(model, played):
    """There the smaller club is often at home, which says nothing about home advantage."""
    cup = played.head(200).assign(competition_id="GER.DFB_POKAL", rate_goals_home=0.4)
    typical = why.typical_differences(model, pd.concat([played, cup]))
    assert list(typical.index) == ["ENG.PL", "GER.BUNDESLIGA"]

    parts = pd.DataFrame({"goals": [0.30], mf.HOME_ADVANTAGE: [0.20]})
    leagues = pd.DataFrame(
        {"goals": [0.05, 0.15], mf.HOME_ADVANTAGE: [0.1, 0.1]}, index=["ENG.PL", "ITA.SERIEA"]
    )
    out = why.centre(parts, pd.Series(["GER.DFB_POKAL"]), leagues).iloc[0]
    assert out["goals"] == pytest.approx(0.20)
    assert out[mf.HOME_ADVANTAGE] == pytest.approx(0.30)


def test_typical_means_the_last_two_seasons(model, played):
    old = played["season"] == "2022-2023"
    skewed = played.assign(rate_goals_home=played["rate_goals_home"].where(~old, 9.0))
    pd.testing.assert_frame_equal(
        why.typical_differences(model, skewed), why.typical_differences(model, played[~old])
    )


def test_a_neutral_ground_gives_nobody_home_advantage():
    parts = {mf.HOME_ADVANTAGE: 0.2, "goals": 0.1}
    facts = mf.match_facts(_prediction(), parts, neutral_venue=True)
    assert [r.signal for r in facts.reasons] == ["goals"]


def test_a_european_match_worked_out_by_hand():
    venue = {"home": 0.27, "away": 0.0}
    model = EuropeanModel(
        kind="european_model", base={"home": 0.18, "away": 0.18},
        venue={"table": venue, "knockout": venue},
        coefficients={"elo": 0.4, "goals": 0.3, "price": 0.1}, unrated_elo=1500.0,
    )
    rows = pd.DataFrame({
        "home_start_elo": [1600.0, 1600.0], "away_start_elo": [1800.0, 1800.0],
        "rate_goals_sup": [-0.5, -0.5], "rate_price_sup": [np.nan, np.nan],
        "table_phase": [True, True], "neutral_venue": [False, True],
    })
    first, neutral = why.european_differences(model, rows).to_dict("records")
    assert first["elo"] == pytest.approx(2 * 0.4 * -200 / 400)
    assert first["goals"] == pytest.approx(2 * 0.3 * -0.5)
    assert first["odds"] == 0.0
    assert first[mf.HOME_ADVANTAGE] == pytest.approx(0.27)
    # Knockout rounds don't pair every club at home and away, so they don't say what is typical.
    history = rows.assign(
        season="2024-2025", competition_id="UEFA.UCL",
        neutral_venue=False, table_phase=[True, False], away_start_elo=[1600.0, 1000.0],
    )
    assert why.typical_european_differences(model, history).loc["UEFA.UCL", "elo"] == 0.0
    # Nobody plays at home on a neutral ground.
    assert neutral[mf.HOME_ADVANTAGE] == pytest.approx(0.0)
    assert mf.HOME_ADVANTAGE not in {r.signal for r in mf.reasons(neutral)}


@pytest.mark.parametrize(("column", "signal"), [
    ("rating_goals_own", "goals"), ("home_goals_against_5", "goals"),
    ("away_venue_conceded_10", "goals"), ("rating_price_missing", "odds"),
    ("rate_sot_sup", "shots"), ("home_xg_for_10", "xg"), ("elo_diff", "elo"),
    ("away_rest_days", "rest"), ("home_matches_14d", "rest"),
    ("h2h_home_ppg", mf.OTHER), ("home_goal_volatility", mf.OTHER),
    ("form_diff_10", mf.OTHER),
])
def test_each_input_belongs_to_a_signal(column, signal):
    assert why.signal_of(column) == signal


@pytest.fixture(scope="module")
def blend() -> tuple[GoalModel, pd.DataFrame]:
    """A model with both halves, in a league where the odds often disagree with goals."""
    rng = np.random.default_rng(23)
    n = 1500
    rates = {}
    for side, level in (("home", 0.4), ("away", 0.15)):
        strength = rng.normal(0, 0.25, n)
        rates[f"rate_goals_{side}"] = np.exp(level + strength + rng.normal(0, 0.25, n))
        rates[f"rate_price_{side}"] = np.exp(level + strength)
        rates[f"rate_sot_{side}"] = np.exp(1.05 + level + strength + rng.normal(0, 0.25, n))
        rates[f"rate_xg_{side}"] = np.where(rng.random(n) < 0.3, np.nan, np.exp(level + strength))
    frame = pd.DataFrame(rates).assign(
        season="2022-2023", competition_id="ENG.PL", rest_diff=0.0, congestion_diff=0.0,
        home_goals=rng.poisson(rates["rate_price_home"]),
        away_goals=rng.poisson(rates["rate_price_away"]),
    )
    frame["result"] = np.select(
        [frame.home_goals > frame.away_goals, frame.home_goals == frame.away_goals],
        ["H", "D"], "A",
    )
    return training.fit_model(frame, list(rates), linear=True), frame


def test_both_halves_of_the_model_still_add_up(blend):
    model, frame = blend
    home, away = model.predict(frame)
    total = why.differences(model, frame).sum(axis=1)
    np.testing.assert_allclose(total, np.log(home / away), atol=1e-9)


@pytest.mark.parametrize("ahead", ["home", "away"])
def test_the_odds_favour_the_club_the_bookmakers_rate_higher(blend, ahead):
    """Also when the goals record favours that club by more.

    The model stores the odds as their distance from the goals record. Read as the
    odds themselves, they would favour the other club here.
    """
    model, frame = blend
    behind = "away" if ahead == "home" else "home"
    match = frame.iloc[[0]].assign(**{
        f"rate_goals_{ahead}": 2.6, f"rate_goals_{behind}": 0.9,
        f"rate_price_{ahead}": 1.7, f"rate_price_{behind}": 1.2,
    })
    centred = why.centre(
        why.differences(model, match), match["competition_id"],
        why.typical_differences(model, frame),
    ).iloc[0]
    odds = next(r for r in mf.reasons(centred.to_dict()) if r.signal == "odds")
    assert odds.favours == ahead


# --- the sheet ------------------------------------------------------------


def test_the_numbers_are_those_a_text_prints():
    facts = mf.match_facts(_prediction(), {"goals": 0.3}, neutral_venue=False)
    assert (facts.home, facts.away) == ("Arsenal", "Leeds United")
    assert facts.competition == "Premier League"
    assert (facts.home_win, facts.draw, facts.away_win) == (62, 21, 17)
    assert (facts.home_goals, facts.away_goals) == (2.0, 1.0)
    assert facts.reasons == (mf.Reason("goals", "home", 0.3),)


@pytest.mark.parametrize(("home", "away", "favourite"), [
    (0.62, 0.17, "home"), (0.17, 0.62, "away"), (0.38, 0.35, "neither"),
    (0.35, 0.38, "neither"),
])
def test_the_favourite(home, away, favourite):
    prediction = _prediction(prob_home=home, prob_away=away)
    facts = mf.match_facts(prediction, {}, neutral_venue=False)
    assert facts.favourite == favourite


def test_two_clubs_with_one_short_name_keep_their_full_names():
    facts = mf.match_facts(
        _prediction(home_team="Barcelona SC", away_team="FC Barcelona"), {},
        neutral_venue=False,
    )
    assert (facts.home, facts.away) == ("Barcelona SC", "FC Barcelona")


@pytest.mark.parametrize(("full", "short"), [
    # The website's own test cases (teamName.test.ts).
    ("Club Atlético de Madrid", "Atlético de Madrid"), ("Málaga CF", "Málaga"),
    ("RCD Espanyol de Barcelona", "Espanyol de Barcelona"), ("Arsenal FC", "Arsenal"),
    ("Rayo Vallecano de Madrid", "Rayo Vallecano de Madrid"),
    ("AC Sparta Praha", "Sparta Praha"), ("FC", "FC"), ("", ""),
])
def test_short_names_match_the_website(full, short):
    assert mf.short_name(full) == short
