"""Online attack/defence ratings (`models.ratings`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from statpitch.models.ratings import MAX_STRENGTH, RatingBook

LEAGUE, SEASON = "ENG.PL", "2023-2024"


def _play(book, home, away, goals, season=SEASON, sot=None):
    book.update(LEAGUE, home, away, season, {"goals": goals, "sot": sot})


def test_reading_features_changes_nothing():
    """The leakage guarantee needs reads to be free of side effects."""
    book = RatingBook()
    _play(book, "A", "B", (3, 0))
    first = book.features(LEAGUE, "A", "C", "2024-2025")
    for _ in range(5):
        book.features(LEAGUE, "A", "C", "2024-2025")
    assert book.features(LEAGUE, "A", "C", "2024-2025") == pytest.approx(first, nan_ok=True)


def test_ratings_recover_a_known_ordering():
    """Simulated clubs with known strengths come back in the right order."""
    rng = np.random.default_rng(7)
    truth = dict(zip("ABCDEF", (0.5, 0.3, 0.1, -0.1, -0.3, -0.5), strict=True))
    book = RatingBook()
    for _ in range(60):
        for home in truth:
            for away in truth:
                if home != away:
                    gap = truth[home] - truth[away]
                    _play(book, home, away, (
                        rng.poisson(1.5 * math.exp(gap)), rng.poisson(1.2 * math.exp(-gap)),
                    ))
    goals = book.signals["goals"]
    estimated = {c: sum(goals.strength(c, SEASON)[:2]) for c in truth}
    assert sorted(estimated, key=estimated.get, reverse=True) == list(truth)


def test_beating_a_strong_club_moves_a_rating_more_than_beating_a_weak_one():
    """Opponent adjustment, which a rolling mean cannot do."""
    def gain(opponent_result):
        book = RatingBook()
        for _ in range(30):
            _play(book, "Opponent", "Filler", opponent_result)
        before = book.signals["goals"].strength("X", SEASON)[0]
        _play(book, "X", "Opponent", (2, 0))
        return book.signals["goals"].strength("X", SEASON)[0] - before

    assert gain((4, 0)) > gain((0, 4))


def test_an_unmeasured_signal_is_missing_rather_than_average():
    book = RatingBook()
    _play(book, "A", "B", (1, 1))
    row = book.features(LEAGUE, "A", "B", SEASON)
    assert math.isnan(row["rate_sot_sup"])
    assert not math.isnan(row["rate_goals_sup"])


def test_a_neutral_venue_removes_home_advantage():
    row = RatingBook().features(LEAGUE, "A", "B", SEASON, neutral=True)
    assert row["rate_goals_home"] == pytest.approx(row["rate_goals_away"])


def test_a_freak_run_cannot_push_a_rating_past_the_bound():
    book = RatingBook()
    for _ in range(400):
        _play(book, "A", "B", (15, 0))
    attack, _, _ = book.signals["goals"].strength("A", SEASON)
    assert attack <= MAX_STRENGTH


def test_a_close_season_shrinks_towards_average():
    book = RatingBook()
    for _ in range(20):
        _play(book, "A", "B", (4, 0))
    now = book.signals["goals"].strength("A", SEASON)[0]
    assert 0 < book.signals["goals"].strength("A", "2024-2025")[0] < now
