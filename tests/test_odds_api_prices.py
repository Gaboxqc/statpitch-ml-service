"""Odds API price capture (matchday build).

Offline. The payload shape is trimmed from a real
`/v4/sports/soccer_epl/odds?regions=eu&markets=h2h` response.

The reason this exists at all: the bookmaker panel here includes **pinnacle**.
MODEL_CARD §5's +0.51% CLV is defined on Pinnacle-referenced selections, and
Phase C recorded the blocker as "Pinnacle is not published in the live fixture
feed" — true of football-data.co.uk, and not of this source.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from statpitch import paths
from statpitch.data import football_data_live as live
from statpitch.data import odds_api
from statpitch.decision import card


def _event(home, away, stamp="2026-08-28T19:00:00Z", *, books=None):
    return {
        "id": "e1", "home_team": home, "away_team": away, "commence_time": stamp,
        "bookmakers": books if books is not None else [
            {"key": "pinnacle", "markets": [{"key": "h2h", "outcomes": [
                {"name": home, "price": 4.70},
                {"name": away, "price": 1.58},
                {"name": "Draw", "price": 4.10},
            ]}]},
            {"key": "betfair_ex_eu", "markets": [{"key": "h2h", "outcomes": [
                {"name": home, "price": 4.90},
                {"name": away, "price": 1.62},
                {"name": "Draw", "price": 4.30},
            ]}]},
            {"key": "williamhill", "markets": [{"key": "h2h", "outcomes": [
                {"name": home, "price": 4.50},
                {"name": away, "price": 1.55},
                {"name": "Draw", "price": 4.00},
            ]}]},
        ],
    }


@pytest.fixture
def payload():
    return [_event("Crystal Palace", "Manchester City")]


# --- the reference Phase C could not reach ------------------------------------

def test_pinnacle_is_carried_in_its_own_column(payload):
    """The blocker Phase C named, removed.

    A rule defined on Pinnacle could be measured backwards and never traded
    forwards, because the free fixture feed does not publish it. This does.
    """
    frame = odds_api.parse_odds(payload, "ENG.PL", cid="T1")
    home = frame[frame["selection_key"] == "1x2_home"].iloc[0]
    assert home["odds_pinnacle"] == pytest.approx(4.70)


def test_the_exchange_is_carried_too(payload):
    frame = odds_api.parse_odds(payload, "ENG.PL", cid="T1")
    home = frame[frame["selection_key"] == "1x2_home"].iloc[0]
    assert home["odds_bfe"] == pytest.approx(4.90)


def test_a_named_book_missing_from_the_panel_is_null_not_zero():
    """Absent is not the same as priced at nothing."""
    thin = [_event("A", "B", books=[
        {"key": "williamhill", "markets": [{"key": "h2h", "outcomes": [
            {"name": "A", "price": 2.0}, {"name": "B", "price": 3.5},
            {"name": "Draw", "price": 3.4},
        ]}]},
    ])]
    frame = odds_api.parse_odds(thin, "ENG.PL", cid="T1")
    assert frame["odds_pinnacle"].isna().all()


# --- FR-16a: the two market numbers stay apart --------------------------------

def test_consensus_is_the_mean_and_the_price_is_the_best(payload):
    frame = odds_api.parse_odds(payload, "ENG.PL", cid="T1")
    home = frame[frame["selection_key"] == "1x2_home"].iloc[0]
    assert home["odds_avg"] == pytest.approx((4.70 + 4.90 + 4.50) / 3)
    assert home["odds_max"] == pytest.approx(4.90)
    assert home["odds_max"] >= home["odds_avg"]


def test_the_book_count_is_recorded(payload):
    frame = odds_api.parse_odds(payload, "ENG.PL", cid="T1")
    assert set(frame["n_books"]) == {3}


def test_an_impossible_price_is_dropped():
    bad = [_event("A", "B", books=[
        {"key": "pinnacle", "markets": [{"key": "h2h", "outcomes": [
            {"name": "A", "price": 1.0}, {"name": "B", "price": 0.5},
            {"name": "Draw", "price": 3.4},
        ]}]},
    ])]
    frame = odds_api.parse_odds(bad, "ENG.PL", cid="T1")
    assert set(frame["selection_key"]) == {"1x2_draw"}


# --- market and selection mapping ---------------------------------------------

def test_outcomes_map_onto_the_projects_selection_names(payload):
    frame = odds_api.parse_odds(payload, "ENG.PL", cid="T1")
    assert set(frame["selection_key"]) == {"1x2_home", "1x2_draw", "1x2_away"}


def test_totals_carry_their_line():
    rows = [_event("A", "B", books=[
        {"key": "pinnacle", "markets": [{"key": "totals", "outcomes": [
            {"name": "Over", "price": 1.9, "point": 2.5},
            {"name": "Under", "price": 1.95, "point": 2.5},
        ]}]},
    ])]
    frame = odds_api.parse_odds(rows, "ENG.PL", cid="T1")
    assert set(frame["selection_key"]) == {"over_2.5", "under_2.5"}


def test_each_handicap_side_is_quoted_at_its_own_line():
    """Unlike football-data's single `AHh`, there is nothing to negate here."""
    rows = [_event("A", "B", books=[
        {"key": "pinnacle", "markets": [{"key": "spreads", "outcomes": [
            {"name": "A", "price": 1.95, "point": -0.5},
            {"name": "B", "price": 1.9, "point": 0.5},
        ]}]},
    ])]
    frame = odds_api.parse_odds(rows, "ENG.PL", cid="T1")
    assert set(frame["selection_key"]) == {"ah_home_-0.5", "ah_away_0.5"}


def test_an_unrecognised_market_is_ignored():
    rows = [_event("A", "B", books=[
        {"key": "pinnacle", "markets": [{"key": "btts", "outcomes": [
            {"name": "Yes", "price": 1.8}, {"name": "No", "price": 2.0},
        ]}]},
    ])]
    assert odds_api.parse_odds(rows, "ENG.PL", cid="T1").empty


def test_an_event_without_a_kickoff_is_dropped():
    rows = [_event("A", "B", stamp=None)]
    assert odds_api.parse_odds(rows, "ENG.PL", cid="T1").empty


# --- what the daily sweep buys ------------------------------------------------

def _daily_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "collect_odds_api.py"
    spec = importlib.util.spec_from_file_location("collect_odds_api", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_a_free_price_from_the_same_minute_does_not_push_out_pinnacle(tmp_path, monkeypatch):
    """Both captures run in one job, seconds apart, and can price the same match.

    The paid rows were dropped as a repeat of the free ones, so the match lost
    its Pinnacle price and the selection rule could not judge it.
    """
    monkeypatch.setenv(odds_api.ENV_KEY, "test-key")
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["collect_odds_api.py", "--competitions", "ENG.PL"])
    monkeypatch.setattr(live, "capture_id", lambda when=None: "20261228T1353Z")
    (tmp_path / "processed").mkdir()
    pd.DataFrame({
        "fixture_id": ["F1"], "competition_id": ["ENG.PL"], "home_team": ["Arsenal FC"],
        "away_team": ["Chelsea FC"], "date": [pd.Timestamp(datetime.now(UTC).date())],
    }).to_parquet(paths.fixtures_file())
    live.append_snapshot(pd.DataFrame({
        "capture_id": "20261228T1353Z", "fixture_id": "F1", "market": "1x2",
        "selection_key": ["1x2_home", "1x2_draw", "1x2_away"],
        "odds_avg": 2.0, "odds_pinnacle": float("nan"),
    }))
    soon = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
    event = _event("Arsenal", "Chelsea", soon)
    monkeypatch.setattr(odds_api, "fetch_events", lambda c, **kw: [event])
    monkeypatch.setattr(odds_api, "fetch_odds", lambda c, **kw: [event])

    assert _daily_script().main() == 0
    saved = pd.read_parquet(paths.live_odds_file())
    assert len(saved) == 6
    assert card.latest_capture(saved)["odds_pinnacle"].notna().all()

    # Running it again in the same minute still adds nothing.
    assert _daily_script().main() == 0
    assert len(pd.read_parquet(paths.live_odds_file())) == 6


def test_the_daily_sweep_buys_only_1x2_even_on_a_match_day(tmp_path, monkeypatch):
    """Totals and handicaps would cost two more credits per competition, which
    the prices near kickoff need."""
    script = _daily_script()
    soon = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
    asked = []
    monkeypatch.setenv(odds_api.ENV_KEY, "test-key")
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["collect_odds_api.py", "--competitions", "ENG.PL"])
    monkeypatch.setattr(
        odds_api, "fetch_events", lambda c, **kw: [_event("A", "B", soon)]
    )
    monkeypatch.setattr(
        # An empty list is a board without prices. None would be a failed request.
        odds_api, "fetch_odds", lambda c, *, markets, budget: asked.append(markets) or []
    )

    assert script.main() == 0
    assert asked == [("h2h",)]


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """Run the daily sweep over two leagues with made-up answers. None is a failure."""
    monkeypatch.setenv(odds_api.ENV_KEY, "test-key")
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    (tmp_path / "processed").mkdir()
    pd.DataFrame({
        "fixture_id": ["F1"], "competition_id": ["ESP.LALIGA"], "home_team": ["A"],
        "away_team": ["B"], "date": [pd.Timestamp(datetime.now(UTC).date())],
    }).to_parquet(paths.fixtures_file())
    monkeypatch.setattr(
        sys, "argv", ["collect_odds_api.py", "--competitions", "ENG.PL", "ESP.LALIGA"]
    )

    def go(events, odds, left=400):
        def answer(competition_id, *, budget, **_):
            budget.remaining = left
            return odds[competition_id]

        monkeypatch.setattr(odds_api, "fetch_events", lambda c, **kw: events[c])
        monkeypatch.setattr(odds_api, "fetch_odds", answer)
        return _daily_script().main()
    return go


def _both(value):
    return {"ENG.PL": value, "ESP.LALIGA": value}


def test_a_refused_key_no_longer_passes_for_a_day_without_matches(sweep):
    assert sweep(_both(None), _both(None)) == 1
    assert sweep(_both([]), _both(None)) == 0


def test_the_sweep_fails_when_it_bought_nothing_it_needed(sweep):
    soon = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
    events = _both([_event("A", "B", soon)])
    assert sweep(events, _both(None)) == 1
    # Bought for one league: its picks are still recorded today.
    assert sweep(events, {"ENG.PL": None, "ESP.LALIGA": [_event("A", "B", soon)]}) == 0


def test_stopping_at_the_reserve_is_not_a_failure(sweep):
    soon = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
    events = _both([_event("A", "B", soon)])
    assert sweep(events, _both(None), left=odds_api.DEFAULT_RESERVE) == 0


# --- the budget must not undercount -------------------------------------------

def test_a_multi_market_request_costs_more_than_one_credit():
    """Billing is per market per region. Counting requests said 7 for a sweep
    the API charged 11 for, and undercounting is the direction that empties a
    monthly budget."""
    budget = odds_api.Budget()

    class Session:
        def get_with_headers(self, url, **kw):
            return b"[]", {"x-requests-remaining": "400", "x-requests-used": "100"}

    odds_api._get(
        "https://x.test/odds", Session(), budget,
        max_age=0, costs_credits=True, cost=3,
    )
    assert budget.spent_this_run == 3
