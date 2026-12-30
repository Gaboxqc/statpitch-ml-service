"""What the other scripts do with cup matches. Offline, in a temporary folder."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from statpitch.data import store
from statpitch.serving import app as serving

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def data(tmp_path, monkeypatch):
    (tmp_path / "processed" / "season").mkdir(parents=True)
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    pd.DataFrame({
        "clubelo_name": ["Man United", "Arsenal", "Inter", "Viking", "Ararat"],
        "country": ["ENG", "ENG", "ITA", "NOR", "ARM"],
    }).to_parquet(tmp_path / "processed" / "clubelo_roster_full.parquet")
    return tmp_path / "processed"


def test_a_european_match_does_not_take_a_clubs_country_away(data, monkeypatch):
    """"UEFA" isn't a country. Overwriting England with it unmapped the league."""
    mapper = script("map_fixture_clubs")
    monkeypatch.setattr(mapper.taxonomy, "get", lambda c: type(
        "C", (), {"competition_type": "league" if c == "ENG.PL" else "continental"}))
    pd.DataFrame([
        ("ENG.PL", "openfootball", "Manchester United FC", "Arsenal FC"),
        ("UEFA.UCL", "espn", "Manchester United FC", "Internazionale"),
        ("UEFA.UCL", "espn", "Viking FK", "Ararat-Armenia"),
    ], columns=["competition_id", "source", "home_team", "away_team"]).to_parquet(
        data / "fixtures.parquet")
    assert mapper.main() == 0
    written = json.loads((data / "fixture_club_elo_map.json").read_text(encoding="utf-8"))
    assert written["matched"] == {
        "Arsenal FC": "Arsenal", "Internazionale": "Inter",
        "Manchester United FC": "Man United", "Viking FK": "Viking",
    }
    # Club Elo's "Ararat" is another club, so this one stays without a rating.
    assert written["unmatched"] == ["Ararat-Armenia"]


def test_the_rated_cup_clubs_get_their_history_fetched(data):
    fetcher = script("fetch_league_club_elo")
    season = fetcher.current_season()
    cups = pd.DataFrame({
        "competition_id": "UEFA.UCL", "source": ["espn", "espn", "openfootball"],
        "season_start_year": [season, season - 1, season], "fixture_id": "x",
        "home_team": ["Viking FK", "Internazionale", "Arsenal"],
        "away_team": ["Ararat-Armenia", "Viking FK", "Viking FK"],
    })
    held = store.season_file("cups", season)
    held.parent.mkdir()
    cups.to_parquet(held)
    roster = pd.read_parquet(data / "clubelo_roster_full.parquet")
    assert fetcher.cup_clubs_needed(roster) == {"Viking": "UEFA.UCL"}


def test_a_corrected_date_moves_the_exact_kickoff_too():
    collector = script("collect_live_odds")
    fixtures = pd.DataFrame({
        "fixture_id": ["cup", "league"], "source": ["espn", "openfootball"],
        "date": pd.Timestamp(2027, 1, 19), "kickoff": "20:00", "date_confirmed": True,
        "kickoff_utc": ["2027-01-19T20:00:00+00:00", None],
    })
    keyed = pd.DataFrame({
        "fixture_id": ["cup", "league"], "kickoff_utc": pd.Timestamp(2027, 1, 20, 17, 45),
    })
    out, _ = collector.correct_dates(fixtures, keyed)
    assert out["kickoff_utc"][0] == "2027-01-20T17:45:00+00:00"
    # A league match's times come from other places; this column is for cups.
    assert pd.isna(out["kickoff_utc"][1])


@pytest.mark.parametrize(("stamp", "shown"), [
    ("2027-01-19T20:00:00+00:00", "2027-01-19T20:00:00+00:00"), (None, None), (float("nan"), None),
])
def test_the_api_gives_the_exact_kickoff_or_null(monkeypatch, stamp, shown):
    engine = serving.predictor()
    listed = engine.artifacts.fixtures.head(1).assign(
        kickoff_utc=pd.Series([stamp], dtype=object).values)
    monkeypatch.setattr(engine.artifacts, "fixtures", listed)
    body = TestClient(serving.app).get("/fixtures/upcoming?from=2000-01-01").json()
    assert [row["kickoff_utc"] for row in body["fixtures"]] == [shown]
