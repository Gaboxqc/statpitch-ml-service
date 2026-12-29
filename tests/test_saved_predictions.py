"""Predictions saved before kickoff. Offline: the match list is faked throughout."""

from __future__ import annotations

import importlib.util
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from statpitch.data import odds_api
from statpitch.data import saved_predictions as sp

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

ARSENAL = "ENG.PL|2026-2027|Arsenal FC|Chelsea FC"
EVERTON = "ENG.PL|2026-2027|Everton FC|Fulham FC"


def at(clock: str, day: int = 2) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(2027, 1, day, hour, minute, tzinfo=UTC)


def table(*, home: float = 0.5, model: str = "statpitch-1", day: int = 2) -> pd.DataFrame:
    return pd.DataFrame({
        "fixture_id": [ARSENAL, EVERTON], "competition_id": "ENG.PL",
        "home_team": ["Arsenal FC", "Everton FC"], "away_team": ["Chelsea FC", "Fulham FC"],
        "date": pd.Timestamp(2027, 1, day),
        "prob_home": [home, 0.4], "prob_draw": [0.8 - home, 0.3], "prob_away": [0.2, 0.3],
        "model_version": model,
    })


def event(home: str, away: str, kickoff: datetime) -> dict:
    return {
        "id": home, "home_team": home, "away_team": away,
        "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def line(saved_at: datetime, kickoff: datetime | None, **changes) -> dict:
    return {
        "fixture_id": ARSENAL, "competition_id": "ENG.PL",
        "kickoff_utc": kickoff and kickoff.isoformat(), "saved_at": saved_at.isoformat(),
        "model_version": "statpitch-1",
        "prob_home": 0.5, "prob_draw": 0.3, "prob_away": 0.2, **changes,
    }


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs the job at a given time. `events=None` means the match list is down."""
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    shutil.copy(SCRIPTS.parent / "data" / "competitions.json", tmp_path)
    (tmp_path / "processed").mkdir()
    spec = importlib.util.spec_from_file_location("save", SCRIPTS / "save_predictions.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def go(now: datetime, events: list[dict] | None, predictions=None, *args: str):
        predictions = table() if predictions is None else predictions
        predictions.to_parquet(tmp_path / "processed" / "predictions.parquet")
        asked = []

        def fetch(competition_id, *, budget, max_age):
            assert max_age == 0, "a cached kickoff can be out of date"
            asked.append(competition_id)
            return events

        monkeypatch.setattr(odds_api, "fetch_events", fetch)
        monkeypatch.setattr(sp, "utc_now", lambda: now)
        assert script.main(list(args)) == 0
        assert asked == ["ENG.PL"]
        return sp.load()

    return go


BOTH = [event("Arsenal", "Chelsea", at("15:00")), event("Everton", "Fulham", at("17:30"))]


# --- what is saved ------------------------------------------------------------

def test_a_line_holds_what_the_design_asks_for(run):
    first = run(at("09:00"), BOTH)[0]
    assert first == {
        "fixture_id": ARSENAL, "competition_id": "ENG.PL",
        "kickoff_utc": "2027-01-02T15:00:00+00:00", "saved_at": "2027-01-02T09:00:00+00:00",
        "model_version": "statpitch-1", "prob_home": 0.5, "prob_draw": 0.3, "prob_away": 0.2,
    }


def test_a_second_run_adds_nothing(run):
    run(at("09:00"), BOTH)
    assert len(run(at("09:30"), BOTH)) == 2


@pytest.mark.parametrize("changed", [table(home=0.6), table(model="statpitch-2")])
def test_a_new_number_or_model_is_a_new_line_and_the_old_one_stays(run, changed):
    before = run(at("09:00"), BOTH)
    after = run(at("10:00"), BOTH, changed)
    assert after[:2] == before
    assert after[2]["fixture_id"] == ARSENAL
    assert len(after) == (3 if changed["model_version"][0] == "statpitch-1" else 4)


def test_rounding_noise_is_not_a_new_prediction(run):
    run(at("09:00"), BOTH)
    assert len(run(at("10:00"), BOTH, table(home=0.5 + 1e-12))) == 2


def test_a_moved_kickoff_is_a_new_line(run):
    run(at("09:00"), BOTH)
    moved = [event("Arsenal", "Chelsea", at("20:00")), BOTH[1]]
    assert [r["kickoff_utc"][11:16] for r in run(at("10:00"), moved)] == [
        "15:00", "17:30", "20:00",
    ]


def test_a_dry_run_writes_nothing(run):
    assert run(at("09:00"), BOTH, None, "--dry-run") == []


def test_only_the_coming_week_is_saved(run):
    far = [event("Arsenal", "Chelsea", at("15:00", day=9)), BOTH[1]]
    assert [r["fixture_id"] for r in run(at("09:00"), far)] == [EVERTON]


def test_a_new_month_starts_a_new_file(tmp_path):
    for now in (at("09:00"), at("09:00") + timedelta(days=31)):
        sp.append([line(now, now + timedelta(days=1))], now, tmp_path)
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["2027-01.jsonl", "2027-02.jsonl"]
    assert len(sp.load(tmp_path)) == 2


# --- what is refused ----------------------------------------------------------

def test_a_match_that_has_started_is_not_saved(run):
    assert [r["fixture_id"] for r in run(at("15:01"), BOTH)] == [EVERTON]


@pytest.mark.parametrize(("clock", "saved"), [("14:44", 2), ("14:45", 1), ("14:59", 1)])
def test_nothing_is_saved_in_the_last_15_minutes(run, clock, saved):
    assert len(run(at(clock), BOTH)) == saved


@pytest.mark.parametrize("clock", ["15:00", "15:30", "14:45"])
def test_the_file_itself_refuses_a_late_prediction(tmp_path, clock):
    """Whatever calls it. One late record and the good one isn't written either."""
    good = line(at(clock), at("20:00"))
    with pytest.raises(sp.LatePrediction):
        sp.append([good, line(at(clock), at("15:00"))], at(clock), tmp_path)
    assert sp.load(tmp_path) == []


def test_a_kickoff_with_an_offset_is_compared_in_utc(tmp_path):
    """20:45 in Madrid is 19:45 UTC. At 20:00 UTC the match is being played."""
    late = line(at("20:00"), None, kickoff_utc="2027-01-02T20:45:00+01:00")
    with pytest.raises(sp.LatePrediction):
        sp.append([late], at("20:00"), tmp_path)


def test_the_schedules_own_kickoff_is_never_used(run):
    """It is local time. Read as UTC, this match would still be 45 minutes away."""
    predictions = table().assign(kickoff="16:00")
    assert [r["fixture_id"] for r in run(at("15:15"), BOTH, predictions)] == [EVERTON]


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 0.9])
def test_numbers_that_are_not_probabilities_are_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="not probabilities"):
        sp.append([line(at("09:00"), at("15:00"), prob_home=bad)], at("09:00"), tmp_path)
    assert sp.load(tmp_path) == []


# --- when the kickoff isn't known ---------------------------------------------

def test_without_kickoff_times_a_match_listed_for_today_is_not_saved(run):
    assert run(at("09:00"), None) == []


def test_without_kickoff_times_a_later_match_is_saved_with_none(run):
    saved = run(at("09:00"), None, table(day=3))
    assert [r["kickoff_utc"] for r in saved] == [None, None]


def test_the_kickoff_we_knew_still_stops_a_late_prediction(run):
    """The list drops matches that have started, and the listed date is provisional."""
    run(at("09:00"), BOTH, table(day=3))
    assert len(run(at("15:30"), [], table(home=0.6, day=3))) == 2


def test_an_outage_does_not_erase_a_known_kickoff(run):
    run(at("09:00"), BOTH)
    assert len(run(at("10:00"), None)) == 2
    assert run(at("10:00"), None, table(home=0.6))[-1]["kickoff_utc"] == (
        "2027-01-02T15:00:00+00:00"
    )


def test_an_unknown_club_leaves_the_kickoff_unknown(run):
    saved = run(at("09:00"), [event("Zzyzx Town", "Chelsea", at("15:00"))], table(day=3))
    assert [r["kickoff_utc"] for r in saved] == [None, None]


# --- which one counts ---------------------------------------------------------

def test_the_last_prediction_before_kickoff_counts():
    lines = [line(at(c), at("15:00"), prob_home=p) for c, p in (("11:00", 0.6), ("09:00", 0.5))]
    assert sp.counted(lines, at("15:00"))["prob_home"] == 0.6


def test_a_prediction_after_the_real_kickoff_never_counts():
    """The match was moved from 20:00 to 15:00 after we last asked."""
    lines = [line(at("09:00"), at("20:00")), line(at("16:00"), at("20:00"), prob_home=0.9)]
    assert sp.counted(lines, at("15:00")) == lines[0]
    assert sp.counted(lines[1:], at("15:00")) is None
    assert sp.counted([line(at("15:00"), None)], at("15:00")) is None


def test_without_a_published_kickoff_the_newest_saved_one_is_used():
    lines = [line(at("09:00"), at("20:00")), line(at("16:00"), at("15:00"))]
    assert sp.counted(lines) == lines[0]
    assert sp.counted([line(at("09:00"), None)]) is None
    assert sp.counted([]) is None


def test_a_kickoff_without_a_time_zone_is_refused():
    with pytest.raises(ValueError, match="time zone"):
        sp.counted([line(at("09:00"), at("15:00"))], datetime(2027, 1, 2, 15))


def test_two_matches_are_never_mixed():
    with pytest.raises(ValueError, match="more than one match"):
        sp.counted([line(at("09:00"), None), line(at("09:00"), None, fixture_id=EVERTON)])


# --- cups ---------------------------------------------------------------------

def test_a_cup_kickoff_comes_from_the_list_and_costs_no_request(run, tmp_path):
    """ESPN's list has the exact time. The unlabelled `kickoff` still doesn't count."""
    tie = "UEFA.UCL|2026-2027|league_phase|Internazionale|Liverpool"
    predictions = pd.concat([
        table(),
        table().iloc[:1].assign(fixture_id=tie, competition_id="UEFA.UCL"),
    ])
    pd.DataFrame({
        "fixture_id": [tie, ARSENAL], "date": pd.Timestamp(2027, 1, 2),
        "kickoff": ["20:00", "11:00"], "kickoff_utc": ["2027-01-02T20:00:00+00:00", None],
    }).to_parquet(tmp_path / "processed" / "fixtures.parquet")
    # `run` checks that only ENG.PL was asked for.
    saved = {r["fixture_id"]: r["kickoff_utc"] for r in run(at("10:00"), BOTH, predictions)}
    assert saved[tie] == "2027-01-02T20:00:00+00:00"
    assert saved[ARSENAL] == "2027-01-02T15:00:00+00:00"
    assert len(run(at("20:30"), BOTH, predictions)) == 3, "the match has started"
