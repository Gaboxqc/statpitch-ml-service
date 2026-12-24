"""Training and live prediction build their features the same way.

They did not, once. Live fixtures arrived under openfootball's club names, matched
nothing in the league history, and were predicted with form, xG and rest days
missing. These tests run the real assembly over two Bundesliga seasons.
"""

from __future__ import annotations

import pandas as pd
import pytest

from statpitch.data import store
from statpitch.features import build as fb
from statpitch.features import pipeline

COMPETITION = "GER.BUNDESLIGA"
SEASONS = ["2022-2023", "2023-2024"]

#: Openfootball spellings. The league history says "Bayern Munich" and "Dortmund".
FIXTURES = pd.DataFrame(
    {
        "fixture_id": ["f1"],
        "competition_id": [COMPETITION],
        "season": ["2023-2024"],
        "date": pd.to_datetime(["2024-05-25"]),
        "home_team": ["FC Bayern München"],
        "away_team": ["Borussia Dortmund"],
    }
)


@pytest.fixture(scope="module")
def tables():
    matches = store.load("matches")
    matches = matches[
        (matches["competition_id"] == COMPETITION) & matches["season"].isin(SEASONS)
    ]
    # FIXTURES stands in for this one, as if it were still to come.
    matches = matches[
        ~(
            (matches["season"] == "2023-2024")
            & (matches["home_team"] == "Bayern Munich")
            & (matches["away_team"] == "Dortmund")
        )
    ]
    ids = set(matches["match_id"])
    odds, xg = store.load("closing_odds"), store.load("match_xg")
    return {
        "matches": matches,
        "cups": store.load("cups").iloc[:0],
        "closing_odds": odds[odds["match_id"].isin(ids)],
        "match_xg": xg[xg["match_id"].isin(ids)],
    }


def _assemble(tables, fixtures=None):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline.store, "load", tables.__getitem__)
        return pipeline.assemble(fixtures)


@pytest.fixture(scope="module")
def assembled(tables):
    return _assemble(tables, FIXTURES)


def test_a_fixture_under_another_spelling_still_has_its_clubs_history(assembled):
    row = assembled.upcoming.iloc[0]
    assert row["home_matches_played"] > 34
    for column in ("home_form_5", "away_xg_for_5", "rate_price_home", "rate_sot_sup"):
        assert pd.notna(row[column]), column
    assert row["home_rest_days"] < 14


def test_no_column_is_emptier_live_than_in_training(assembled):
    columns = fb.feature_columns(assembled.history)
    assert pipeline.coverage_gap(assembled.history, assembled.upcoming, columns) == {}


def test_a_column_that_goes_missing_live_is_reported(assembled):
    broken = assembled.upcoming.assign(home_form_5=float("nan"))
    gaps = pipeline.coverage_gap(assembled.history, broken, ["home_form_5"])
    assert list(gaps) == [f"{COMPETITION}:home_form_5"]


def test_fixtures_carry_no_outcome(assembled):
    assert "result" not in assembled.upcoming.columns
    assert assembled.history["result"].notna().all()


def test_asking_about_fixtures_changes_no_training_row(tables, assembled):
    alone = _assemble(tables).history
    pd.testing.assert_frame_equal(alone, assembled.history, check_dtype=False)


def test_a_match_never_sees_its_own_price_shots_or_xg(tables, assembled):
    """The price feeds ratings, so this is the one that would look like genius."""
    last = assembled.history.sort_values(["date", "match_id"]).iloc[-1]["match_id"]
    without = {
        **tables,
        "closing_odds": tables["closing_odds"].query("match_id != @last"),
        "match_xg": tables["match_xg"].query("match_id != @last"),
        "matches": tables["matches"].assign(
            home_shots_target=lambda d: d["home_shots_target"].where(d["match_id"] != last)
        ),
    }
    columns = fb.feature_columns(assembled.history)
    a, b = (
        frame.set_index("match_id").loc[last, columns].astype(float)
        for frame in (assembled.history, _assemble(without).history)
    )
    pd.testing.assert_series_equal(a, b)


def test_the_ratings_returned_are_the_ones_after_the_last_result(assembled):
    row = assembled.upcoming.iloc[0]
    clubs = [assembled.spellings[c] for c in ("FC Bayern München", "Borussia Dortmund")]
    now = assembled.ratings.features(COMPETITION, *clubs, "2023-2024")
    assert now["rate_goals_home"] == pytest.approx(row["rate_goals_home"])


def test_a_listed_fixture_that_has_been_played_is_not_predicted_again(tables):
    """The list is weekly and results are daily; 68 of these existed on one Thursday."""
    match = tables["matches"].sort_values("date").iloc[-1]
    stale = FIXTURES.assign(
        date=match["date"], home_team=match["home_team"], away_team=match["away_team"]
    )
    both = pd.concat([stale, FIXTURES.assign(fixture_id="f2")], ignore_index=True)
    assert list(_assemble(tables, both).upcoming["match_id"]) == ["f2"]


@pytest.mark.parametrize(
    ("competition_id", "same_match"), [(COMPETITION, True), ("UEFA.UCL", False)]
)
def test_two_months_apart_is_a_postponement_in_a_league_and_a_rematch_in_a_cup(
    tables, assembled, competition_id, same_match
):
    results = tables["matches"].assign(competition_id=competition_id)
    match = results.sort_values("date").iloc[0]
    listed = FIXTURES.assign(
        competition_id=competition_id, season=match["season"],
        date=match["date"] + pd.Timedelta(days=60),
        home_team=match["home_team"], away_team=match["away_team"],
    )
    played = pipeline.already_played(listed, [results], assembled.index)
    assert played.tolist() == [same_match]
