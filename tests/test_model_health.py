"""The model alerts: each planted fault is noticed, and healthy past seasons are not."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from statpitch.data import scores, store
from statpitch.data.identity import ClubIndex
from statpitch.features import build as fb
from statpitch.features import pipeline
from statpitch.ops import alerts, model_health

NORMAL_GAP = 0.01116
TRAINED_ON = ["2023-2024", "2024-2025"]


# --- sources ------------------------------------------------------------------

@pytest.fixture(scope="module")
def tables():
    matches = store.load("matches")
    matches = matches[matches["season"] >= "2021-2022"]
    odds = store.load("closing_odds")
    held = model_health.matches_with(
        matches, odds[odds["match_id"].isin(set(matches["match_id"]))], store.load("match_xg")
    )
    return matches, held


@pytest.fixture(scope="module")
def past(tables):
    """Every season the model learned from. None of them had a silent source."""
    matches, held = tables
    matches = matches[matches["season"] <= "2024-2025"]
    ids = set(matches["match_id"])
    return matches, {source: found & ids for source, found in held.items()}


def without(held, source, matches):
    return {**held, source: held[source] - set(matches["match_id"])}


def test_two_past_seasons_raise_no_alarm(past):
    matches, held = past
    for season, learned in (
        ("2023-2024", ["2021-2022", "2022-2023"]), ("2024-2025", ["2022-2023", "2023-2024"])
    ):
        days = matches.loc[matches["season"] == season, "date"]
        # Two weeks are two rounds at most, so every result is among some latest 20.
        for day in pd.date_range(days.min(), days.max(), freq="14D"):
            findings = model_health.check_sources(matches[matches["date"] <= day], held, learned)
            assert findings == {"source-odds": None, "source-shots": None, "source-xg": None}, day


@pytest.mark.parametrize("source", ["odds", "shots", "xg"])
def test_a_source_that_stops_is_noticed_and_only_that_one(past, source):
    matches, held = past
    latest = matches[matches["date"] > matches["date"].max() - pd.Timedelta(days=30)]
    findings = model_health.check_sources(matches, without(held, source, latest), TRAINED_ON)
    assert {key for key, problem in findings.items() if problem} == {f"source-{source}"}
    assert "Premier League (0 of 20)" in findings[f"source-{source}"].happened


def test_a_league_that_never_had_a_source_does_not_miss_it(past):
    """The model learned without xG for Dutch, Portuguese and Turkish matches."""
    matches, held = past
    problem = model_health.check_sources(matches, {**held, "xg": set()}, TRAINED_ON)["source-xg"]
    assert problem is None  # Without xG in training there is nothing to miss.
    latest = matches[matches["season"] == "2024-2025"].groupby("competition_id").tail(20)
    problem = model_health.check_sources(
        matches, without(held, "xg", latest), TRAINED_ON
    )["source-xg"]
    assert "Bundesliga" in problem.happened and "Eredivisie" not in problem.happened


def test_the_alarm_rings_at_the_eleventh_blank_of_twenty(past):
    matches, held = past
    league = matches[matches["competition_id"] == "ENG.PL"].sort_values("date", kind="stable")
    for blanks, rings in ((10, False), (11, True)):
        cut = without(held, "odds", league.tail(blanks))
        problem = model_health.check_sources(league, cut, TRAINED_ON)["source-odds"]
        assert bool(problem) is rings


# --- clubs and inputs, on a season stopped half-way ------------------------------

COMPETITION = "GER.BUNDESLIGA"
HALF_WAY = pd.Timestamp("2025-01-05")


def stopped_at(day=HALF_WAY) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Results up to `day`, and the rest of 2024/25 as if it were still to come."""
    every = store.load("matches")
    every = every[(every["competition_id"] == COMPETITION) & (every["season"] <= "2024-2025")
                  & (every["season"] >= "2021-2022")]
    played, later = every[every["date"] < day], every[every["date"] >= day]
    listed = later.assign(fixture_id="listed|" + later["match_id"]).drop(columns="match_id")
    ids = set(played["match_id"])
    odds, xg = store.load("closing_odds"), store.load("match_xg")
    return {
        "matches": played, "cups": store.load("cups").iloc[:0],
        "closing_odds": odds[odds["match_id"].isin(ids)], "match_xg": xg[xg["match_id"].isin(ids)],
    }, listed


def assemble(rename=None) -> tuple[pipeline.Assembled, pd.DataFrame]:
    tables, listed = stopped_at()
    sides = ["home_team", "away_team"]
    listed[sides] = listed[sides].replace(rename or {})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline.store, "load", tables.__getitem__)
        return pipeline.assemble(listed), tables["matches"]


@pytest.fixture(scope="module")
def half_way():
    return assemble()


def test_a_normal_season_has_no_unknown_club_and_no_blank_input(half_way):
    built, played = half_way
    assert len(built.upcoming) > 100
    assert model_health.check_clubs(built.upcoming, played, built.index) == {"unknown-club": None}
    columns = fb.feature_columns(built.history)
    assert model_health.check_inputs(built.history, built.upcoming, columns) == {
        "blank-inputs": None
    }


def test_one_club_under_a_strange_name_is_named_as_code():
    built, played = assemble(rename={"Dortmund": "@everyone Zzyzx"})
    problem = model_health.check_clubs(built.upcoming, played, built.index)["unknown-club"]
    assert "- Bundesliga: `@everyone Zzyzx`" in problem.happened
    assert problem.happened.count("\n") == 1
    # Too few blanks for the other check, which is why this one exists.
    columns = fb.feature_columns(built.history)
    assert model_health.check_inputs(built.history, built.upcoming, columns)["blank-inputs"] is None


def test_a_promoted_club_is_not_unknown_before_its_league_has_settled_in():
    names = [f"Club {n}" for n in range(12)]
    played = pd.DataFrame({
        "competition_id": COMPETITION, "season": "2024-2025", "home_goals": 1,
        "home_team": [names[n % 10] for n in range(30)],
        "away_team": [names[(n + 1) % 10] for n in range(30)],
    })
    coming = pd.DataFrame({
        "competition_id": [COMPETITION], "season": ["2024-2025"],
        "home_team": [names[0]], "away_team": [names[11]],
    })
    index = ClubIndex(formal={})
    early = model_health.check_clubs(coming, played.iloc[:29], index)
    assert early == {"unknown-club": None}
    assert "`Club 11`" in model_health.check_clubs(coming, played, index)["unknown-club"].happened


def test_blank_inputs_are_noticed(half_way):
    built, _ = half_way
    columns = fb.feature_columns(built.history)
    broken = built.upcoming.assign(home_form_5=float("nan"), away_form_5=float("nan"))
    happened = model_health.check_inputs(built.history, broken, columns)["blank-inputs"].happened
    assert f"Bundesliga: 2 of {len(columns)} inputs" in happened and "100%" in happened


def test_a_fault_that_lasts_does_not_become_normal(half_way):
    """The current season used to be part of the yardstick."""
    built, _ = half_way
    now = pd.concat([built.history, built.upcoming.assign(home_form_5=float("nan"))])
    now.loc[now["season"] == "2024-2025", "home_form_5"] = float("nan")
    now["season"] = now["season"].replace({"2024-2025": "2026-2027"})
    coming = now[now["match_id"].isin(built.upcoming["match_id"])]
    assert list(pipeline.coverage_gap(now, coming, ["home_form_5"])) == [
        f"{COMPETITION}:home_form_5"
    ]


def test_the_last_matches_of_a_season_are_too_few_to_judge(half_way):
    built, played = half_way
    last = built.upcoming.tail(model_health.MIN_COMING - 1).assign(home_form_5=float("nan"))
    assert model_health.check_inputs(built.history, last, ["home_form_5"]) == {}
    assert model_health.check_clubs(last.iloc[:0], played, built.index) == {}


# --- accuracy -----------------------------------------------------------------

#: 2024/25 by a model trained up to 2023/24, from `training.walk_forward`: the log loss
#: of the model and of the closing odds for all 2,692 league matches that had both.
GAPS = Path(__file__).parent / "data" / "gaps_2024_2025.csv"


def score(number=0, *, model=1.0, market=0.99, when="2026-12-28", **more) -> dict:
    return {
        "fixture_id": f"m{number}", "competition_id": "ENG.PL", "kickoff_utc": when,
        "model_version": "model-1", "log_loss": model, "brier": 0.6, "market_log_loss": market,
        "closing_source": scores.CLOSING_SOURCE, **more,
    }


@pytest.fixture(scope="module")
def season():
    rows = pd.read_csv(GAPS)
    return [
        score(f"{n:05}", model=r.log_loss, market=r.market_log_loss, when=r.date,
              competition_id=r.competition_id)
        for n, r in enumerate(rows.itertuples())
    ]


def judged(season, extra=0.0, start=0) -> list[tuple[int, dict]]:
    """What the check says at the end of each match day."""
    moved = [{**r, "log_loss": r["log_loss"] + extra * (n >= start)} for n, r in enumerate(season)]
    ends = [
        n for n in range(1, len(moved) + 1)
        if n == len(moved) or moved[n]["kickoff_utc"] != moved[n - 1]["kickoff_utc"]
    ]
    return [(n, model_health.check_accuracy(moved[:n], NORMAL_GAP)) for n in ends]


def test_a_normal_season_never_rings(season):
    days = judged(season)
    assert len(season) == 2692 and len(days) == 196
    assert not [n for n, findings in days if findings.get("accuracy")]
    # And it did look: from the first 100 matches on it said "healthy" at least once.
    assert {"accuracy": None} in [findings for _, findings in days]


def test_a_broken_model_rings_within_weeks(season):
    """0.113 is what blank inputs cost on six past seasons."""
    rang = [n for n, findings in judged(season, extra=0.113) if findings.get("accuracy")]
    assert rang and rang[0] < 150


def test_a_model_that_breaks_half_way_is_noticed(season):
    rang = [
        n for n, findings in judged(season, extra=0.113, start=1500) if findings.get("accuracy")
    ]
    assert rang and 1500 < rang[0] < 1800


def spread(excess: float, matches=400) -> list[dict]:
    """Gaps that average `excess` standard errors above the normal gap."""
    unit = (matches / (matches - 1)) ** 0.5 / matches ** 0.5
    middle = NORMAL_GAP + excess * unit
    return [score(n, model=2.0 + middle + (-1) ** n, market=2.0) for n in range(matches)]


def test_between_two_and_three_standard_errors_an_issue_stays_as_it_is():
    assert model_health.check_accuracy(spread(1.9), NORMAL_GAP) == {"accuracy": None}
    assert model_health.check_accuracy(spread(2.5), NORMAL_GAP) == {}
    assert model_health.check_accuracy(spread(3.1), NORMAL_GAP)["accuracy"]


def test_a_model_better_than_normal_is_healthy():
    assert model_health.check_accuracy(spread(-9), NORMAL_GAP) == {"accuracy": None}


def test_too_few_matches_say_nothing():
    assert model_health.check_accuracy(spread(50, matches=98), NORMAL_GAP) == {}
    assert model_health.check_accuracy(spread(50, matches=100), NORMAL_GAP)["accuracy"]


def test_only_the_latest_400_league_matches_count():
    old = [score(f"old{n}", model=9.0 + n % 2, when="2026-08-20") for n in range(500)]
    cups = [
        score(f"cup{n}", model=9.0 + n % 2, competition_id="UEFA.UCL",
              closing_source=scores.OWN_CLOSING_SOURCE) for n in range(500)
    ]
    unpriced = [score(f"no{n}", market=None, closing_source=None) for n in range(500)]
    found = model_health.check_accuracy([*spread(0), *old, *cups, *unpriced], NORMAL_GAP)
    assert found == {"accuracy": None}


def test_the_issue_shows_where_the_gap_is():
    bad = [{**r, "competition_id": "ITA.SERIEA", "model_version": "model-2"} if n % 4 == 0 else r
           for n, r in enumerate(spread(8))]
    happened = model_health.check_accuracy(bad, NORMAL_GAP)["accuracy"].happened
    assert "last 400 league matches" in happened
    assert "| Serie A | 100 |" in happened and "| Premier League | 300 |" in happened
    assert "| model-2 | 100 |" in happened


# --- as issues ------------------------------------------------------------------

def test_every_finding_has_a_name_an_issue_can_carry(half_way, past):
    built, _ = half_way
    matches, held = past
    findings = {
        **model_health.check_sources(matches, held, TRAINED_ON),
        **model_health.check_clubs(built.upcoming, matches, built.index),
        **model_health.check_accuracy(spread(5), NORMAL_GAP),
    }
    problem, now = findings["accuracy"], datetime(2027, 1, 3, tzinfo=UTC)
    for key in findings:
        text = alerts.body(key, problem, now - timedelta(days=1), now, 2)
        assert alerts._MARK.match(text), key
    assert json.dumps(dataclasses.asdict(problem))


def test_pretending_plants_four_faults_and_the_real_checks_notice(half_way, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_health.py"
    spec = importlib.util.spec_from_file_location("check_health", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    tables, listed = stopped_at()
    record = SimpleNamespace(
        train_seasons=["2021-2022", "2022-2023", "2023-2024"],
        feature_columns=fb.feature_columns(half_way[0].history),
        metrics={"vs_market": {"all": {"gap": NORMAL_GAP}}},
    )
    monkeypatch.setattr(store, "load", tables.__getitem__)
    monkeypatch.setattr(script, "fixtures", lambda: listed)
    monkeypatch.setattr(script.release, "ensure_local", lambda version: Path(version))
    monkeypatch.setattr(script.versions.Entry, "load", lambda directory: record)
    findings = script.pretend_model(datetime(2025, 1, 5, tzinfo=UTC))
    assert {key: problem.title for key, problem in findings.items()} == {
        "test-source-odds": "Closing odds stopped arriving",
        "test-unknown-club": "A league club isn't recognised",
        "test-blank-inputs": "The model's inputs are blank",
        "test-accuracy": "The model is less accurate than it should be",
    }
