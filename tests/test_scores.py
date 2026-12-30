"""Scoring finished matches. Offline: results and odds are written by the tests."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from statpitch.data import performance, scores
from statpitch.data import saved_predictions as sp

ROOT = Path(__file__).resolve().parents[1]

ARSENAL = "ENG.PL|2026-2027|Arsenal FC|Chelsea FC"
MATCH = "ENG.PL|2027-01-02|Arsenal|Chelsea"

#: Adds up to 101.9%, and without that margin to exactly 6/11, 3/11 and 2/11.
PRICES = (1.80, 3.60, 5.40)


def at(clock: str, day: int = 2, month: int = 1) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime(2027, month, day, hour, minute, tzinfo=UTC)


MORNING, KICKOFF = at("09:00"), at("15:00")
NEXT_DAY = at("09:00", day=3)


def prediction(saved_at: datetime = MORNING, kickoff: datetime | None = KICKOFF, **changes):
    return {
        "fixture_id": ARSENAL, "competition_id": "ENG.PL",
        "kickoff_utc": kickoff and kickoff.isoformat(), "saved_at": saved_at.isoformat(),
        "model_version": "statpitch-1",
        "prob_home": 0.5, "prob_draw": 0.3, "prob_away": 0.2, **changes,
    }


def result(home_goals: int = 2, away_goals: int = 1, **changes) -> pd.DataFrame:
    return pd.DataFrame([{
        "match_id": MATCH, "competition_id": "ENG.PL", "season": "2026-2027",
        "date": pd.Timestamp(2027, 1, 2), "kickoff_local": "15:00",
        "home_team": "Arsenal", "away_team": "Chelsea",
        "home_goals": home_goals, "away_goals": away_goals, **changes,
    }])


def closing(prices: tuple = PRICES, snapshot: str = "close") -> pd.DataFrame:
    return pd.DataFrame({
        "match_id": MATCH, "market": "1x2", "snapshot": snapshot,
        "selection": list(scores.OUTCOMES), "odds_avg": prices,
    })


def score(predictions=None, matches=None, odds=None, scored=(), now=NEXT_DAY):
    return scores.score_finished(
        [prediction()] if predictions is None else predictions,
        result() if matches is None else matches,
        closing() if odds is None else odds,
        pd.DataFrame(), scored, lambda _: "proportional", now,
    )


# --- the numbers --------------------------------------------------------------

def test_the_example_worked_out_by_hand():
    """Task 12's plan. Home wins: -ln(0.5), 0.5² + 0.3² + 0.2², and -ln(6/11)."""
    assert score().records == [{
        "fixture_id": ARSENAL, "competition_id": "ENG.PL",
        "kickoff_utc": "2027-01-02T15:00:00+00:00", "model_version": "statpitch-1",
        "predicted_at": "2027-01-02T09:00:00+00:00", "scored_at": "2027-01-03T09:00:00+00:00",
        "home_goals": 2, "away_goals": 1, "result": "home",
        "log_loss": 0.693147, "brier": 0.38,
        "closing_home": 0.545455, "closing_draw": 0.272727, "closing_away": 0.181818,
        "closing_source": "football-data average", "devig_method": "proportional",
        "market_log_loss": 0.606136,
    }]


@pytest.mark.parametrize(("goals", "name", "model", "brier", "market"), [
    ((1, 1), "draw", 0.3, 0.5**2 + 0.7**2 + 0.2**2, 3 / 11),
    ((0, 1), "away", 0.2, 0.5**2 + 0.3**2 + 0.8**2, 2 / 11),
])
def test_a_draw_and_an_away_win(goals, name, model, brier, market):
    record = score(matches=result(*goals)).records[0]
    assert record["result"] == name
    assert record["log_loss"] == pytest.approx(-math.log(model), abs=1e-6)
    assert record["brier"] == pytest.approx(brier, abs=1e-6)
    assert record["market_log_loss"] == pytest.approx(-math.log(market), abs=1e-6)


def test_the_margin_is_removed_the_way_chosen_for_that_league():
    asked = []

    def method_for(competition_id):
        asked.append(competition_id)
        return "power"

    record = scores.score_finished(
        [prediction()], result(), closing(), pd.DataFrame(), [], method_for, NEXT_DAY
    ).records[0]
    assert asked == ["ENG.PL"]
    assert record["devig_method"] == "power"
    assert record["closing_home"] != 0.545455


def test_an_impossible_forecast_is_not_infinite():
    assert math.isfinite(scores.log_loss({"home": 0.0, "draw": 0.5, "away": 0.5}, "home"))


# --- which prediction counts --------------------------------------------------

def test_a_prediction_made_after_kickoff_is_never_scored():
    late = prediction(at("15:30"), kickoff=at("17:00"), prob_home=0.98, prob_draw=0.01,
                      prob_away=0.01)
    assert score([late]).records == []
    assert score([prediction(), late]).records[0]["log_loss"] == 0.693147


def test_only_the_last_model_before_kickoff_is_scored():
    newer = prediction(at("12:00"), model_version="statpitch-2", prob_home=0.6, prob_draw=0.2)
    records = score([prediction(), newer]).records
    assert [r["model_version"] for r in records] == ["statpitch-2"]


@pytest.mark.parametrize(("date", "utc"), [
    (pd.Timestamp(2027, 1, 2), 15), (pd.Timestamp(2027, 4, 10), 14),
])
def test_published_kickoffs_are_uk_time_in_winter_and_summer(date, utc):
    kickoff = scores.published_kickoff({"date": date, "kickoff_local": "15:00"})
    assert kickoff == datetime(date.year, date.month, date.day, utc, tzinfo=UTC)


def test_a_match_moved_to_another_day_uses_its_real_kickoff():
    moved = result(date=pd.Timestamp(2027, 1, 20))
    lines = [prediction(), prediction(at("09:00", day=19), at("15:00", day=20), prob_home=0.6,
                                      prob_draw=0.2)]
    record = score(lines, moved, now=at("09:00", day=21)).records[0]
    assert record["kickoff_utc"] == "2027-01-20T15:00:00+00:00"
    assert record["predicted_at"] == "2027-01-19T09:00:00+00:00"


def test_without_a_published_kickoff_the_saved_one_is_used():
    record = score(matches=result(kickoff_local=None)).records[0]
    assert record["kickoff_utc"] == "2027-01-02T15:00:00+00:00"


def test_without_any_kickoff_nothing_is_scored():
    assert score([prediction(kickoff=None)], result(kickoff_local=None)).records == []


# --- closing odds -------------------------------------------------------------

@pytest.mark.parametrize("odds", [
    pd.DataFrame(), closing((1.80, None, 5.40)), closing((1.80, 0.0, 5.40)),
    closing(snapshot="preclose"),
])
def test_a_match_without_closing_odds_is_still_scored(odds):
    record = score(odds=odds).records[0]
    assert record["log_loss"] == 0.693147
    assert {record[k] for k in record if k.startswith(("closing", "devig", "market"))} == {None}


def test_closing_odds_that_arrive_later_add_a_line():
    first = score(odds=pd.DataFrame()).records
    second = score(scored=first).records
    assert second[0]["market_log_loss"] == 0.606136
    assert performance.current(first + second) == second


def test_a_revised_closing_price_changes_nothing():
    assert score(odds=closing((1.81, 3.60, 5.40)), scored=score().records).records == []


# --- corrections --------------------------------------------------------------

def test_a_second_run_adds_nothing():
    assert score(scored=score().records, now=at("09:00", day=4)).records == []


def test_a_corrected_result_adds_a_line_and_the_last_one_counts():
    first = score().records
    second = score(matches=result(2, 2), scored=first).records
    assert [r["result"] for r in second] == ["draw"]
    assert performance.current(first + second) == second


def test_a_kickoff_corrected_to_before_the_prediction_takes_the_score_back():
    first = score().records
    early = result(kickoff_local="08:00")
    second = score(matches=early, scored=first).records
    assert second[0]["withdrawn"] is True
    assert performance.current(first + second) == []
    assert score(matches=early, scored=first + second).records == []
    assert len(score(scored=first + second).records) == 1


# --- what someone should look at ----------------------------------------------

def test_an_unknown_club_is_reported_and_never_guessed():
    stranger = prediction(fixture_id="ENG.PL|2026-2027|Arsenal FC|Unknown Town")
    report = score([stranger], now=at("16:00", day=5))
    assert report.records == []
    assert report.overdue == [stranger["fixture_id"]]
    assert report.unpredicted == [MATCH]


def test_a_result_is_overdue_only_after_three_days():
    none_yet = result(None, None)
    assert score(matches=none_yet, now=at("14:00", day=5)).overdue == []
    assert score(matches=none_yet, now=at("16:00", day=5)).overdue == [ARSENAL]


def test_matches_from_before_the_record_started_are_not_reported():
    other = prediction(at("16:00"), at("15:00", day=9), fixture_id=ARSENAL.replace("Chel", "Ful"))
    assert score([other]).unpredicted == []


def test_a_cup_tie_is_left_for_later():
    tie = prediction(fixture_id="ENG.FA_CUP|2026-2027|final|Arsenal FC|Chelsea FC")
    assert score([tie]).records == []


# --- the script ---------------------------------------------------------------

@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    shutil.copy(ROOT / "data" / "decision_config.json", tmp_path)
    season = tmp_path / "processed" / "season" / "2026"
    season.mkdir(parents=True)
    result().to_parquet(season / "matches_clean.parquet")
    closing().to_parquet(season / "closing_odds.parquet")
    spec = importlib.util.spec_from_file_location("score", ROOT / "scripts/score_predictions.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(sp, "utc_now", lambda: NEXT_DAY)
    sp.append([prediction()], at("09:00"))

    def go(*args: str) -> list[dict]:
        assert script.main(list(args)) == 0
        return scores.load()

    return go


def test_the_script_writes_one_line_to_the_months_file(run, tmp_path):
    run()
    lines = (tmp_path / "live/scores/2027-01.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["fixture_id"] for line in lines] == [ARSENAL]
    assert len(run()) == 1


def test_a_dry_run_writes_nothing(run):
    assert run("--dry-run") == []


def test_a_number_that_is_not_json_writes_nothing(tmp_path):
    good, bad = score().records[0], {"log_loss": math.nan}
    with pytest.raises(ValueError):
        scores.append([good, bad], NEXT_DAY, tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- cups ---------------------------------------------------------------------

TIE = "UEFA.UCL|2026-2027|round_of_16|Internazionale|Liverpool"


def tie(fixture_id: str = TIE, **changes) -> pd.DataFrame:
    return pd.DataFrame([{
        "match_id": "UEFA.UCL|2027-01-02|round_of_16|Internazionale|Liverpool",
        "fixture_id": fixture_id, "competition_id": "UEFA.UCL", "season": "2026-2027",
        "date": pd.Timestamp(2027, 1, 2), "kickoff_utc": "2027-01-02T15:00:00+00:00",
        "home_team": "Internazionale", "away_team": "Liverpool",
        "home_goals": 1, "away_goals": 1, "home_goals_aet": 2, "away_goals_aet": 1, **changes,
    }])


def score_cup(cups, *lines, now=NEXT_DAY, own_prices=()):
    saved = lines or (prediction(fixture_id=TIE, competition_id="UEFA.UCL"),)
    return scores.score_finished(
        saved, result(), closing(), pd.DataFrame(), [], lambda _: "proportional", now, cups=cups,
        own_prices=own_prices,
    )


def near_kickoff(captured_at: datetime) -> dict:
    prices = dict(zip(scores.OUTCOMES, PRICES, strict=True))
    return {
        "fixture_id": TIE, "captured_at": captured_at.isoformat(),
        "average": prices, "best": prices,
    }


def test_a_cup_match_is_scored_on_90_minutes_next_to_our_own_closing_price():
    """1-1 after 90 minutes and 2-1 after extra time is a draw: -ln(0.3), and the
    bookmakers' -ln(3/11)."""
    (record,) = score_cup(tie(), own_prices=[near_kickoff(at("14:20"))]).records
    assert (record["fixture_id"], record["result"]) == (TIE, "draw")
    assert record["log_loss"] == pytest.approx(-math.log(0.3), abs=1e-6)
    assert record["market_log_loss"] == pytest.approx(-math.log(3 / 11), abs=1e-6)
    assert record["closing_source"] == "The Odds API average"


@pytest.mark.parametrize("own_prices", [
    [], [near_kickoff(at("11:59"))], [near_kickoff(at("15:01"))],
], ids=["none", "too early", "during the match"])
def test_a_cup_match_without_a_closing_price_is_scored_without_the_market(own_prices):
    (record,) = score_cup(tie(), own_prices=own_prices).records
    assert record["log_loss"] == pytest.approx(-math.log(0.3), abs=1e-6)
    assert record["market_log_loss"] is None and record["closing_source"] is None


def test_the_same_clubs_in_another_round_are_another_match():
    other = tie(TIE.replace("round_of_16", "league_phase"))
    report = score_cup(other, now=at("09:00", day=6))
    assert report.records == [] and report.overdue == [TIE]


def test_a_cup_prediction_after_kickoff_is_never_scored():
    late = prediction(at("15:30"), at("17:00"), fixture_id=TIE, competition_id="UEFA.UCL")
    report = score_cup(tie(), late)
    assert report.records == []


def test_cup_results_from_before_espn_have_no_id_and_are_skipped():
    old = tie().drop(columns=["fixture_id", "kickoff_utc"])
    assert score_cup(old).records == []
    assert score_cup(pd.concat([old, tie()], ignore_index=True)).records != []


def test_a_cup_match_without_a_prediction_is_reported():
    report = score_cup(tie(), prediction())
    assert report.unpredicted == ["UEFA.UCL|2027-01-02|round_of_16|Internazionale|Liverpool"]
