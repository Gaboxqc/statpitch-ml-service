"""Settlement of real-shaped entries (`ops.jobs.settle_ledger`)."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from statpitch.data import closing_odds, performance
from statpitch.decision import clv_tracker as clv
from statpitch.ops import jobs

FLAGGED = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
LATER = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)
FIXTURE = "GER.BUNDESLIGA|2026-2027|FC Bayern München|SV Werder Bremen"


def _entry(
    selection="1x2_home", source=clv.PriceSource.BEST, fixture=FIXTURE, odds_taken=1.50
):
    return clv.flag(
        fixture_id=fixture, competition_id="GER.BUNDESLIGA", selection=selection,
        market_family="1x2", odds_taken=odds_taken, price_source=source, p_model=0.68,
        q_fair=0.68, grade="C", stake_fraction=0.01, kelly_lambda=0.25, w=0.0,
        config_version="test", now=FLAGGED,
    )


@pytest.fixture
def ledger_path(tmp_path):
    return tmp_path / "ledger.jsonl"


@pytest.fixture
def results():
    # football-data's spelling, as in the real results file.
    return pd.DataFrame(
        {
            "match_id": ["m1"], "competition_id": ["GER.BUNDESLIGA"],
            "season": ["2026-2027"], "date": [pd.Timestamp("2026-12-18")],
            "home_team": ["Bayern Munich"], "away_team": ["Werder Bremen"],
            "home_goals": [3], "away_goals": [1],
        }
    )


@pytest.fixture
def odds():
    return pd.DataFrame(
        {
            "match_id": "m1", "snapshot": "close", "market": "1x2",
            "selection": ["home", "draw", "away"],
            "odds_avg": [1.38, 5.2, 7.5], "odds_max": [1.44, 5.6, 8.4],
            "odds_pinnacle": [1.40, 5.3, 7.9],
        }
    )


def _settle(ledger_path, results, odds, *entries, now=LATER, own_prices=()):
    ledger = clv.BetLedger(ledger_path)
    for entry in entries:
        ledger.append(entry)
    outcome = jobs.settle_ledger(
        now=now, ledger_path=ledger_path, results=results, odds=odds, own_prices=list(own_prices)
    )
    return outcome, clv.BetLedger(ledger_path).entries


def test_a_played_match_settles_across_the_two_name_spellings(ledger_path, results, odds):
    outcome, (entry,) = _settle(ledger_path, results, odds, _entry())
    assert outcome.counts["settled"] == 1
    assert entry.result == "won"
    assert entry.profit == pytest.approx(0.01 * 0.50)


def test_a_best_price_closes_against_the_best_price(ledger_path, results, odds):
    _, (entry,) = _settle(ledger_path, results, odds, _entry())
    assert entry.odds_closing == pytest.approx(1.44)
    assert entry.clv_pct == pytest.approx(1.50 / 1.44 - 1)


def test_an_entry_mislabelled_consensus_is_not_credited_with_the_spread(
    ledger_path, results, odds
):
    """Closing this against 1.38 would report +8.7% that never existed."""
    _, (entry,) = _settle(
        ledger_path, results, odds, _entry(source=clv.PriceSource.CONSENSUS)
    )
    assert entry.price_source == "best"
    assert entry.clv_pct == pytest.approx(1.50 / 1.44 - 1)


def test_a_losing_selection_loses_its_stake(ledger_path, results, odds):
    _, (entry,) = _settle(ledger_path, results, odds, _entry(selection="1x2_away"))
    assert entry.result == "lost"
    assert entry.profit == pytest.approx(-0.01)


def test_a_match_without_a_closing_price_stays_pending(ledger_path, results, odds):
    outcome, (entry,) = _settle(ledger_path, results, odds.iloc[0:0], _entry())
    assert not entry.is_settled
    assert outcome.counts["unresolved"] == 1


def test_an_entry_that_never_settles_is_reported(ledger_path, results, odds):
    ghost = _entry(fixture="GER.BUNDESLIGA|2026-2027|Nobody|Nowhere")
    outcome, _ = _settle(
        ledger_path, results, odds, ghost, now=datetime(2027, 1, 20, tzinfo=UTC)
    )
    assert any("still have no result" in w for w in outcome.warnings)


def test_settling_again_changes_nothing(ledger_path, results, odds):
    _settle(ledger_path, results, odds, _entry())
    before = ledger_path.read_text(encoding="utf-8")
    jobs.settle_ledger(now=LATER, ledger_path=ledger_path, results=results, odds=odds)
    assert ledger_path.read_text(encoding="utf-8") == before


def test_settling_leaves_every_other_line_as_it_was(ledger_path, results, odds):
    """An old row has no label, and must not gain one because another settled."""
    import json

    old = json.loads(_entry(fixture="GER.BUNDESLIGA|2026-2027|Nobody|Nowhere").to_json())
    del old["evidence"], old["shown"]
    line = json.dumps(old)
    ledger_path.write_text(line + "\n", encoding="utf-8")
    _, entries = _settle(ledger_path, results, odds, _entry())
    assert ledger_path.read_text(encoding="utf-8").splitlines()[0] == line
    assert [(e.evidence, e.is_settled) for e in entries] == [("legacy", False), ("legacy", True)]


def test_a_pick_nobody_priced_keeps_its_result_out_of_the_averages(
    ledger_path, results, odds
):
    """Five of the first 57 were like this, and one NaN makes every average NaN."""
    unpriced = _entry(selection="1x2_draw", odds_taken=float("nan"))
    _, entries = _settle(ledger_path, results, odds, _entry(), unpriced)
    assert entries[1].result == "lost"
    assert entries[1].profit is None
    assert entries[1].clv_pct is None
    report = clv.report(entries)
    assert report.n == 1
    assert report.mean_clv == pytest.approx(1.50 / 1.44 - 1)


# --- cups ---------------------------------------------------------------------

TIE = "UEFA.UCL|2026-2027|round_of_16|Internazionale|Liverpool"
#: Averages without a margin, so the fair chances are 50%, 25% and 25%.
CLOSE = {
    "fixture_id": TIE, "captured_at": "2026-12-18T19:30:00+00:00",
    "average": {"home": 2.0, "draw": 4.0, "away": 4.0},
    "best": {"home": 2.1, "draw": 4.4, "away": 4.5},
}


def _cup_pick(selection="1x2_draw", fixture=TIE, competition="UEFA.UCL"):
    return clv.flag(
        fixture_id=fixture, competition_id=competition, selection=selection,
        market_family="1x2", odds_taken=4.84, price_source=clv.PriceSource.BEST, p_model=0.24,
        q_fair=0.24, grade="C", stake_fraction=0.0, kelly_lambda=0.25, w=0.0,
        config_version="test", evidence=clv.Evidence.EXPERIMENTAL, shown=True, now=FLAGGED,
    )


@pytest.fixture
def ties(results):
    """1-1 after 90 minutes and 2-1 after extra time, beside a league result."""
    tie = {
        "match_id": "t1", "competition_id": "UEFA.UCL", "season": "2026-2027",
        "date": pd.Timestamp("2026-12-18"), "home_team": "Internazionale",
        "away_team": "Liverpool", "home_goals": 1, "away_goals": 1,
        "home_goals_aet": 2, "away_goals_aet": 1,
        "fixture_id": TIE, "kickoff_utc": "2026-12-18T20:00:00+00:00",
    }
    return pd.concat([results, pd.DataFrame([tie])], ignore_index=True)


def test_a_cup_pick_settles_on_90_minutes_and_our_own_closing_price(ledger_path, ties, odds):
    """By hand: a draw at 25% that was 24% when picked gained 0.25 / 0.24 - 1 = 4.17%.
    One unit at 4.84 returns 3.84."""
    outcome, (entry,) = _settle(ledger_path, ties, odds, _cup_pick(), own_prices=[CLOSE])
    assert (entry.result, entry.odds_closing, entry.closing_captured_at) == (
        "won", 4.4, "2026-12-18T19:30:00+00:00"
    )
    assert entry.gain == pytest.approx(0.25 / 0.24 - 1)
    assert entry.unit_profit == pytest.approx(3.84)
    assert entry.profit == 0
    assert outcome.counts["settled"] == 1 and outcome.warnings == []


def test_the_side_that_won_in_extra_time_still_lost_the_bet(ledger_path, ties, odds):
    _, (entry,) = _settle(ledger_path, ties, odds, _cup_pick("1x2_home"), own_prices=[CLOSE])
    assert entry.result == "lost"


@pytest.mark.parametrize("captured", [
    None, "2026-12-18T10:00:00+00:00", "2026-12-18T20:05:00+00:00",
])
def test_a_cup_pick_without_a_closing_price_gets_its_result_only(
    ledger_path, ties, odds, captured
):
    """Nothing saved, saved too early, or saved during the match."""
    prices = [{**CLOSE, "captured_at": captured}] if captured else []
    outcome, (entry,) = _settle(ledger_path, ties, odds, _cup_pick(), own_prices=prices)
    assert entry.result == "won"
    assert (entry.odds_closing, entry.closing_captured_at, entry.gain) == (None, None, None)
    assert "Is the odds timer on?" in outcome.warnings[0]
    total = performance.pick_totals([entry])
    assert (total["picks"], total["settled"], total["without_closing_price"]) == (1, 0, 1)
    assert total["average_gain"] is None and total["profit_units"] is None


def test_a_cup_match_without_a_result_stays_pending(ledger_path, results, odds):
    outcome, (entry,) = _settle(ledger_path, results, odds, _cup_pick(), own_prices=[CLOSE])
    assert not entry.is_settled
    assert outcome.counts["unresolved"] == 1


def test_a_league_and_a_cup_pick_settle_together_and_only_once(ledger_path, ties, odds):
    _, entries = _settle(ledger_path, ties, odds, _entry(), _cup_pick(), own_prices=[CLOSE])
    assert [e.odds_closing for e in entries] == [1.44, 4.4]
    assert entries[0].closing_captured_at is None
    before = ledger_path.read_bytes()
    jobs.settle_ledger(
        now=LATER, ledger_path=ledger_path, results=ties, odds=odds, own_prices=[]
    )
    assert ledger_path.read_bytes() == before


def test_the_stored_results_carry_what_a_cup_pick_needs(tmp_path, monkeypatch, ties):
    """The job reads its own files here, as on GitHub."""
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    (tmp_path / "processed").mkdir()
    ties.iloc[:1].drop(columns=["fixture_id", "kickoff_utc"]).to_parquet(
        tmp_path / "processed" / "matches_clean.parquet"
    )
    ties.iloc[1:].to_parquet(tmp_path / "processed" / "cup_matches.parquet")
    path = tmp_path / "ledger.jsonl"
    clv.BetLedger(path).append(_cup_pick())
    closing_odds.append([CLOSE], FLAGGED)
    assert jobs.settle_ledger(now=LATER, ledger_path=path).counts["settled"] == 1
    assert clv.BetLedger(path).entries[0].odds_closing == 4.4
