"""Prices saved close to kickoff. Offline: The Odds API is faked throughout."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from statpitch import taxonomy
from statpitch.data import closing_odds, espn, odds_api

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def at(clock: str, day: int = 2) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(2027, 1, day, hour, minute, tzinfo=UTC)


def match(home: str, away: str, kickoff: datetime, *, books=("pinnacle", "williamhill")) -> dict:
    return {
        "id": f"{home}-{away}", "home_team": home, "away_team": away,
        "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bookmakers": [
            {"key": book, "markets": [{"key": "h2h", "outcomes": [
                {"name": home, "price": 2.0}, {"name": "Draw", "price": 3.4},
                {"name": away, "price": 4.0},
            ]}]}
            for book in books
        ],
    }


class FakeApi:
    """Premier League only. Counts what is bought."""

    def __init__(self, events):
        self.events = events
        self.bought = 0
        self.fail = False
        self.unreachable = False
        self.remaining = 400

    def fetch_events(self, competition_id, *, budget, max_age):
        assert max_age == 0, "a cached kickoff can be out of date"
        budget.observe({"x-requests-remaining": str(self.remaining)})
        if self.unreachable:
            return None
        return self.events if competition_id == "ENG.PL" else []

    def fetch_odds(self, competition_id, *, budget):
        if self.fail or budget.exhausted:
            return None
        self.bought += 1
        budget.observe({"x-requests-used": str(500 - self.remaining + self.bought)})
        return self.events


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs the job at a given time and returns its exit code."""
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    monkeypatch.setenv(odds_api.ENV_KEY, "test-key")
    (tmp_path / "processed").mkdir()
    pd.DataFrame({
        "fixture_id": ["F1", "F2"], "competition_id": "ENG.PL",
        "home_team": ["Arsenal FC", "Everton FC"],
        "away_team": ["Chelsea FC", "Fulham FC"],
        "date": pd.Timestamp("2027-01-02"),
    }).to_parquet(tmp_path / "processed" / "fixtures.parquet")
    script = _script("collect_closing_odds")

    def go(api: FakeApi, now: datetime, *args: str) -> int:
        monkeypatch.setattr(odds_api, "fetch_events", api.fetch_events)
        monkeypatch.setattr(odds_api, "fetch_odds", api.fetch_odds)
        monkeypatch.setattr(closing_odds, "utc_now", lambda: now)
        return script.main(list(args))

    return go


# --- when it buys -------------------------------------------------------------

def test_nothing_is_bought_until_a_match_is_about_to_start(run):
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"))])
    assert run(api, at("13:40")) == 0
    assert api.bought == 0
    assert run(api, at("14:10")) == 0
    assert api.bought == 1


def test_a_second_start_buys_nothing(run):
    """The timer and GitHub's backup schedule can both start the job."""
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"))])
    run(api, at("14:10"))
    run(api, at("14:11"))
    run(api, at("14:40"))
    assert api.bought == 1
    assert len(closing_odds.load()) == 1


def test_one_purchase_covers_a_match_up_to_three_hours_later(run):
    api = FakeApi([
        match("Arsenal", "Chelsea", at("15:00")), match("Everton", "Fulham", at("17:10")),
    ])
    for clock in ("14:10", "14:40", "15:10", "16:10", "16:40", "17:10"):
        assert run(api, at(clock)) == 0
    assert api.bought == 1
    assert {r["fixture_id"] for r in closing_odds.load()} == {"F1", "F2"}


def test_a_match_beyond_three_hours_is_bought_again_and_not_saved_early(run):
    api = FakeApi([
        match("Arsenal", "Chelsea", at("15:00")), match("Everton", "Fulham", at("17:30")),
    ])
    run(api, at("14:10"))
    assert [r["home"] for r in closing_odds.load()] == ["Arsenal"]
    run(api, at("16:40"))
    assert api.bought == 2
    assert [r["home"] for r in closing_odds.load()] == ["Arsenal", "Everton"]


def test_a_failed_first_try_is_repeated_at_the_next_start(run):
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"))])
    api.fail = True
    assert run(api, at("14:10")) == 1
    api.fail = False
    assert run(api, at("14:40")) == 0
    assert len(closing_odds.load()) == 1


def test_a_match_moved_later_gets_a_new_price(run):
    run(FakeApi([match("Arsenal", "Chelsea", at("15:00"))]), at("14:10"))
    moved = FakeApi([match("Arsenal", "Chelsea", at("19:00"))])
    run(moved, at("18:10"))
    assert moved.bought == 1


def test_a_match_that_has_started_is_never_saved(run):
    """The API can still list it, with prices from during the match."""
    api = FakeApi([
        match("Arsenal", "Chelsea", at("15:00")), match("Everton", "Fulham", at("16:00")),
    ])
    run(api, at("15:10"))
    assert [r["home"] for r in closing_odds.load()] == ["Everton"]


def test_the_price_is_found_again_across_a_month_change(run):
    kickoff = datetime(2027, 2, 1, 0, 20, tzinfo=UTC)
    api = FakeApi([match("Arsenal", "Chelsea", kickoff)])
    run(api, datetime(2027, 1, 31, 23, 40, tzinfo=UTC))
    run(api, datetime(2027, 2, 1, 0, 10, tzinfo=UTC))
    assert api.bought == 1


def test_a_dry_run_buys_and_saves_nothing(run):
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"))])
    assert run(api, at("14:10"), "--dry-run") == 0
    assert api.bought == 0
    assert closing_odds.load() == []


# --- the credits --------------------------------------------------------------

def test_it_may_spend_credits_the_daily_job_must_leave(run):
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"))])
    api.remaining = odds_api.DEFAULT_RESERVE - 1
    assert run(api, at("14:10")) == 0
    assert api.bought == 1


def test_it_stops_at_its_own_reserve_and_says_so(run):
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"))])
    api.remaining = closing_odds.RESERVE
    assert run(api, at("14:10")) == 1
    assert api.bought == 0


# --- failures are visible -----------------------------------------------------

def test_a_missing_key_fails(run, monkeypatch):
    monkeypatch.delenv(odds_api.ENV_KEY)
    assert run(FakeApi([]), at("14:10")) == 1


def test_unreadable_kickoff_times_fail(run):
    api = FakeApi([])
    api.unreachable = True
    assert run(api, at("14:10")) == 1


def test_a_match_no_bookmaker_prices_is_reported_not_saved(run, caplog):
    api = FakeApi([match("Arsenal", "Chelsea", at("15:00"), books=())])
    assert run(api, at("14:10")) == 0
    assert closing_odds.load() == []
    assert "no bookmaker prices Arsenal v Chelsea" in caplog.text


# --- what it saves ------------------------------------------------------------

def test_an_unknown_club_is_saved_without_a_fixture_never_guessed(run, caplog):
    run(FakeApi([match("Zzyzx Rovers", "Qwerty Town", at("15:00"))]), at("14:10"))
    (record,) = closing_odds.load()
    assert record["fixture_id"] is None
    assert record["pinnacle"] == {"home": 2.0, "draw": 3.4, "away": 4.0}
    assert "not matched to a fixture" in caplog.text


def test_a_record_holds_the_prices_and_when_they_were_taken(run):
    run(FakeApi([match("Arsenal", "Chelsea", at("15:00"))]), at("14:10"))
    (record,) = closing_odds.load()
    assert record["fixture_id"] == "F1"
    assert record["event_id"] == "Arsenal-Chelsea"
    assert record["kickoff_utc"] == "2027-01-02T15:00:00+00:00"
    assert record["captured_at"] == "2027-01-02T14:10:00+00:00"
    assert record["books"] == 2
    assert record["credits_used"] == 101


def test_without_pinnacle_the_price_is_null_not_another_bookmakers(run):
    run(FakeApi([match("Arsenal", "Chelsea", at("15:00"), books=("williamhill",))]), at("14:10"))
    (record,) = closing_odds.load()
    assert record["pinnacle"] is None
    assert record["average"]["home"] == 2.0


def test_earlier_lines_are_never_rewritten(run):
    run(FakeApi([match("Arsenal", "Chelsea", at("15:00"))]), at("14:10"))
    path = closing_odds.month_file(at("14:10"))
    before = path.read_bytes()
    run(FakeApi([match("Everton", "Fulham", at("20:00"))]), at("19:10"))
    assert path.read_bytes().startswith(before)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


# --- the report ---------------------------------------------------------------

def _daily(home: str, away: str, kickoff: datetime, captured: datetime, pinnacle=2.0):
    return {
        "capture_id": captured.isoformat(), "captured_at": captured.isoformat(),
        "competition_id": "ENG.PL", "market": "1x2", "fd_home": home, "fd_away": away,
        "kickoff_utc": pd.Timestamp(kickoff.replace(tzinfo=None)), "odds_pinnacle": pinnacle,
    }


def _near(home: str, away: str, kickoff: datetime, captured: datetime) -> dict:
    return {
        "competition_id": "ENG.PL", "home": home, "away": away,
        "kickoff_utc": kickoff.isoformat(), "captured_at": captured.isoformat(),
        "pinnacle": {"home": 2.0, "draw": 3.4, "away": 4.0}, "credits_used": 40,
    }


def _coverage(records, daily):
    return closing_odds.coverage(records, pd.DataFrame(daily), at("00:00"), at("23:59"))


def test_a_match_with_only_a_morning_price_is_a_miss():
    table = _coverage([], [_daily("Arsenal", "Chelsea", at("20:00"), at("11:30"))])
    assert table["covered"].tolist() == [False]
    assert table["hours_before"].tolist() == [8.5]


def test_the_last_price_before_kickoff_decides():
    table = _coverage(
        [_near("Arsenal", "Chelsea", at("20:00"), at("19:10"))],
        [_daily("Arsenal", "Chelsea", at("20:00"), at("11:30"))],
    )
    assert table["covered"].tolist() == [True]
    assert table["hours_before"].tolist() == [0.83]


def test_a_match_pinnacle_never_priced_is_not_counted():
    daily = [_daily("Arsenal", "Chelsea", at("20:00"), at("11:30"), pinnacle=None)]
    assert _coverage([], daily).empty


def test_a_postponed_match_is_not_a_miss():
    later = at("20:00") + timedelta(days=10)
    daily = [
        _daily("Arsenal", "Chelsea", at("20:00"), at("08:00")),
        _daily("Arsenal", "Chelsea", later, at("12:00")),
    ]
    assert _coverage([], daily).empty


def test_the_report_names_the_miss_and_the_credits(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    monkeypatch.setattr(closing_odds, "utc_now", lambda: at("23:00", day=11))
    (tmp_path / "processed").mkdir()
    pd.DataFrame([
        _daily("Arsenal", "Chelsea", at("20:00", 10), at("11:30", 10)),
        _daily("Everton", "Fulham", at("20:00", 10), at("11:30", 10)),
    ]).to_parquet(tmp_path / "processed" / "live_odds.parquet")
    closing_odds.append(
        [_near("Everton", "Fulham", at("20:00", 10), at("19:10", 10))], at("19:10", 10)
    )

    assert _script("report_closing_odds").main(["--days", "3"]) == 0
    out = capsys.readouterr().out
    assert "2027-01-10: 1 of 2 within 3 hours" in out
    assert "MISS 20:00  8.50 h before  ENG.PL  Arsenal v Chelsea" in out
    assert "Credits used in 2027-01: 40 of 500, on course for 113" in out


def test_the_saved_file_is_plain_json_lines(run):
    run(FakeApi([match("Arsenal", "Chelsea", at("15:00"))]), at("14:10"))
    lines = closing_odds.month_file(at("14:10")).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["home"] for line in lines] == ["Arsenal"]


# --- the price a cup match closes at --------------------------------------------

TIE, KICKOFF = "UEFA.UCL|2026-2027|league_phase|Inter|Liverpool", at("20:00")


def saved(captured: datetime, fixture_id: str | None = TIE, **changes) -> dict:
    prices = {"home": 2.0, "draw": 3.4, "away": 4.0}
    return {
        "fixture_id": fixture_id, "captured_at": captured.isoformat(),
        "kickoff_utc": KICKOFF.isoformat(), "average": prices, "best": prices, **changes,
    }


@pytest.mark.parametrize(("clock", "counts"), [
    ("16:59", False), ("17:01", True), ("19:59", True), ("20:00", False), ("20:01", False),
])
def test_a_closing_price_is_from_the_last_three_hours_and_before_kickoff(clock, counts):
    record = saved(at(clock))
    assert closing_odds.closing_price([record], TIE, KICKOFF) == (record if counts else None)


def test_the_last_price_counts_whatever_the_order():
    early, late = saved(at("17:30")), saved(at("19:20"))
    for records in ([early, late], [late, early]):
        assert closing_odds.closing_price(records, TIE, KICKOFF) is late


def test_a_price_taken_during_a_match_that_was_brought_forward_is_refused():
    """The record still says 20:00. The result says it started at 18:00."""
    during, before = saved(at("19:20")), saved(at("17:20"))
    assert closing_odds.closing_price([during], TIE, at("18:00")) is None
    assert closing_odds.closing_price([before, during], TIE, at("18:00")) is before


def test_other_matches_and_incomplete_prices_are_skipped():
    complete = saved(at("18:00"))
    records = [
        complete, saved(at("19:00"), "another"), saved(at("19:00"), None),
        saved(at("19:30"), average=None, best=None),
    ]
    assert closing_odds.closing_price(records, TIE, KICKOFF) is complete


def test_every_cup_that_closes_here_has_results_prices_and_no_archive():
    """Without all three its picks would never settle, or settle twice over."""
    for cup in closing_odds.CUPS:
        assert cup in espn.LEAGUES and cup in odds_api.SPORT_KEYS
        competition = taxonomy.get(cup)
        assert competition.live_odds_coverage and not competition.benchmark_coverage
