"""One name per club across sources (`data.identity`)."""

from __future__ import annotations

import pandas as pd
import pytest

from statpitch import paths
from statpitch.data import store
from statpitch.data.identity import NOT_THE_SAME_CLUB, ClubIndex, merge_conflicts


@pytest.fixture(scope="module")
def index() -> ClubIndex:
    return ClubIndex.load()


@pytest.mark.parametrize(
    ("results_name", "fixture_name"),
    [
        ("Bayern Munich", "FC Bayern München"),
        ("Man City", "Manchester City FC"),
        ("Ath Madrid", "Club Atlético de Madrid"),
        ("Sp Lisbon", "Sporting Clube de Portugal"),
        ("Buyuksehyr", "İstanbul Başakşehir"),
        ("PSV Eindhoven", "PSV"),
        # Two Porto bets stayed pending because these had no alias.
        ("Gil Vicente", "Gil Vicente FC"),
        ("Famalicao", "FC Famalicão"),
        ("Heerenveen", "SC Heerenveen"),
        ("Genclerbirligi", "Gençlerbirligi"),
    ],
)
def test_the_results_file_and_the_fixture_list_agree(index, results_name, fixture_name):
    """The join that was empty for every live prediction."""
    assert index.canonical(results_name, "2026-2027") == index.canonical(
        fixture_name, "2026-2027"
    )


def test_one_club_is_one_club_across_competitions(index):
    assert index.canonical("Manchester City") == index.canonical("Man City", "2023-2024")


@pytest.mark.parametrize(
    ("small", "big"),
    [
        ("Viktoria Köln", "1. FC Köln"),
        ("Atlético Baleares", "Atlético Madrid"),
        ("TSV Schott Mainz", "1. FSV Mainz 05"),
        ("Türkgücü München", "TSV 1860 München"),
    ],
)
def test_a_namesake_does_not_inherit_the_bigger_club(index, small, big):
    assert index.canonical(small) == small
    assert index.canonical(small) != index.canonical(big)


def test_no_quarantined_name_survives_in_the_index(index):
    assert not NOT_THE_SAME_CLUB & set(index.formal)


def test_an_awarded_result_does_not_fork_the_club(index):
    assert index.canonical("Spezia Calcio            [awarded]") == index.canonical(
        "Spezia Calcio"
    )


def test_a_reused_name_still_depends_on_the_season(index):
    assert index.canonical("Erzurumspor", "1999-2000") != index.canonical(
        "Erzurumspor", "2026-2027"
    )


def test_an_unknown_club_keeps_its_own_name(index):
    assert index.canonical("Slimbridge AFC") == "Slimbridge AFC"


def test_merge_conflicts_reports_two_clubs_under_one_name():
    raw = pd.DataFrame(
        {"competition_id": ["X"], "season": ["2025-2026"], "home_team": ["A"], "away_team": ["B"]}
    )
    assert merge_conflicts(raw, raw.assign(away_team="A"))
    assert not merge_conflicts(raw, raw)


def test_no_two_league_clubs_are_merged_in_the_real_archive(index):
    matches = store.load("matches")
    assert merge_conflicts(matches, index.apply(matches)) == {}


def test_every_club_in_a_live_league_fixture_has_league_history():
    """Fails when a promoted club or a renamed fixture source breaks the join."""
    matches = store.load("matches")
    fixtures = pd.read_parquet(paths.fixtures_file())
    index = ClubIndex.load().learn(matches, fixtures)
    history = index.apply(matches)
    known = set(history["home_team"]) | set(history["away_team"])

    leagues = fixtures[fixtures["competition_id"].isin(set(matches["competition_id"]))]
    listed = index.apply(leagues)
    unknown = (set(listed["home_team"]) | set(listed["away_team"])) - known
    assert unknown == set()
