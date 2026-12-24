"""The ratings the API carries for pairings nobody precomputed."""

from __future__ import annotations

import pytest

from statpitch.models.rating_glm import RatingGLM
from statpitch.models.ratings import RatingBook
from statpitch.models.snapshot import MIN_MATCHES, RatingSnapshot
from statpitch.serving.predictor import Artifacts, Predictor

SEASON = "2026-2027"


@pytest.fixture
def snapshot() -> RatingSnapshot:
    book = RatingBook()
    for _ in range(MIN_MATCHES):
        for competition_id in ("ENG.PL", "ENG.FA_CUP"):
            book.update(competition_id, "Strong", "Weak", SEASON, {"goals": (3, 0)})
    book.update("ENG.PL", "Strong", "Newcomer", SEASON, {"goals": (1, 1)})
    unit = {"goals_own": 1.0}
    return RatingSnapshot(
        book=book,
        glm=RatingGLM({"home": 0.0, "away": 0.0}, {"home": unit, "away": unit}),
        season=SEASON,
        model_version="goals-test",
        results_through="2026-12-20",
        rho={"ENG.PL": 0.05},
        aliases={"Strong FC": "Strong"},
    )


def test_the_better_club_is_favoured_home_and_away(snapshot):
    home, away, rho = snapshot.rates("ENG.PL", "Strong", "Weak")
    assert home > away
    assert rho == 0.05
    home, away, _ = snapshot.rates("ENG.PL", "Weak", "Strong")
    assert home < away


def test_a_club_is_found_under_any_spelling(snapshot):
    assert snapshot.rates("ENG.PL", "Strong FC", "Weak") == snapshot.rates(
        "ENG.PL", "Strong", "Weak"
    )


def test_a_club_with_little_history_is_declined(snapshot):
    assert snapshot.rates("ENG.PL", "Strong", "Newcomer") is None
    assert snapshot.rates("ENG.PL", "Strong", "Never heard of") is None


def test_an_unseen_competition_is_declined(snapshot):
    assert snapshot.rates("ESP.LALIGA", "Strong", "Weak") is None


def test_a_round_trip_changes_no_prediction(snapshot, tmp_path):
    path = tmp_path / "snapshot.json"
    snapshot.save(path)
    loaded = RatingSnapshot.load(path)
    assert loaded.rates("ENG.PL", "Strong FC", "Weak") == pytest.approx(
        snapshot.rates("ENG.PL", "Strong FC", "Weak"), abs=1e-5
    )
    assert loaded.results_through == "2026-12-20"


def test_clubs_long_gone_are_not_written(snapshot, tmp_path):
    snapshot.book.update("ENG.PL", "Old", "Older", "2019-2020", {"goals": (1, 0)})
    path = tmp_path / "snapshot.json"
    snapshot.save(path)
    assert "Old" not in RatingSnapshot.load(path).book.signals["goals"].clubs


def test_the_api_uses_it_for_leagues_and_says_so(snapshot):
    engine = Predictor(Artifacts(snapshot=snapshot))
    league = engine.predict("ENG.PL", "Strong", "Weak").as_dict()
    assert league["prediction_source"] == "rating_model"
    assert league["prediction_model_version"] == "goals-test"
    # Neither club has a Club Elo rating, and both have been measured.
    assert league["fully_rated"]


def test_cups_and_unknown_clubs_keep_the_elo_formula(snapshot):
    """Measured: the formula is better in continental ties (MODEL_CARD §14)."""
    engine = Predictor(Artifacts(snapshot=snapshot))
    assert engine.predict("ENG.FA_CUP", "Strong", "Weak").source == "elo-poisson"
    assert engine.predict("ENG.PL", "Strong", "Nobody").source == "elo-poisson"
