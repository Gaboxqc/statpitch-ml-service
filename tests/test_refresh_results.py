"""Fetching the current season (`data.refresh`), with every source faked."""

from __future__ import annotations

import pandas as pd
import pytest

from statpitch.data import football_data, openfootball, refresh, store, understat


def _matches(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(n)],
            "competition_id": "ENG.PL",
            "season": "2026-2027",
            "date": pd.date_range("2026-08-15", periods=n),
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_goals": 1,
            "away_goals": 0,
        }
    )


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    state = {"matches": _matches(3)}

    def down(*_args, **_kwargs):
        raise ConnectionError("source is down")

    monkeypatch.setattr(football_data, "download_all", lambda **_: [])
    monkeypatch.setattr(football_data, "build", lambda _: (state["matches"], pd.DataFrame()))
    monkeypatch.setattr(openfootball, "build_all", down)
    monkeypatch.setattr(understat, "fetch_all", down)
    return state


def test_league_results_land_even_when_the_optional_sources_are_down(sources):
    report = refresh.refresh(2026)
    assert report.added == {"matches": 3}
    assert report.latest_result == "2026-08-17"
    assert len(report.problems) == 2
    assert len(store.load("matches")) == 3


def test_a_second_run_adds_only_what_is_new(sources):
    refresh.refresh(2026)
    sources["matches"] = _matches(5)
    assert refresh.refresh(2026).added["matches"] == 2


def test_no_league_results_is_an_error_not_an_empty_success(sources):
    sources["matches"] = _matches(0)
    with pytest.raises(football_data.IngestError):
        refresh.refresh(2026)


def test_a_truncated_download_cannot_delete_results(sources):
    refresh.refresh(2026)
    sources["matches"] = _matches(1)
    with pytest.raises(store.ShrinkageError):
        refresh.refresh(2026)
    assert len(store.load("matches")) == 3


@pytest.mark.parametrize(
    ("today", "season"), [("2026-12-24", 2026), ("2027-05-01", 2026), ("2027-07-01", 2027)]
)
def test_the_season_turns_over_in_july(today, season):
    assert refresh.current_season(pd.Timestamp(today)) == season
