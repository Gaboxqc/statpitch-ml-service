"""`GET /performance`: totals of the scored predictions. Offline, made-up scores."""

from __future__ import annotations

import json
import subprocess
import sys
from math import log

import pytest
from fastapi.testclient import TestClient

from statpitch.data import performance as pf
from statpitch.decision import clv_tracker as clv
from statpitch.serving import app as serving

OLD, NEW, UNSCORED = "statpitch-1", "statpitch-2", "statpitch-3"


def scored(fixture: str, model: float = 0.5, market: float | None = 6 / 11, **changes) -> dict:
    """One line, from the probabilities the model and the market gave the result."""
    return {
        "fixture_id": fixture, "competition_id": "ENG.PL", "model_version": OLD,
        "log_loss": round(-log(model), 6), "brier": 0.38,
        "market_log_loss": None if market is None else round(-log(market), 6), **changes,
    }


#: Task 13's plan, worked out by hand there.
EXAMPLE = [scored("a"), scored("b", 0.40, 0.35, brier=0.505)]


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """Write score lines, start the API on them, and send one request."""
    monkeypatch.setattr(serving.paths, "scores_dir", lambda: tmp_path / "scores")
    monkeypatch.setattr(serving.paths, "saved_predictions_dir", lambda: tmp_path / "saved")
    monkeypatch.setattr(serving.paths, "bet_ledger_file", lambda: tmp_path / "ledger.jsonl")

    def _ask(lines: list[dict] | str, path: str = "/performance", **params):
        for name in ("scores", "saved"):
            (tmp_path / name).mkdir(exist_ok=True)
        text = lines if isinstance(lines, str) else "".join(json.dumps(x) + "\n" for x in lines)
        (tmp_path / "scores" / "2027-01.jsonl").write_text(text, encoding="utf-8")
        (tmp_path / "saved" / "2027-01.jsonl").write_text(
            "".join(json.dumps({"model_version": v}) + "\n" for v in (OLD, NEW, UNSCORED)),
            encoding="utf-8",
        )
        with TestClient(serving.app) as client:
            return client.get(path, params=params)

    return _ask


# --- the numbers --------------------------------------------------------------

def test_the_example_worked_out_by_hand():
    assert pf.totals(EXAMPLE) == {
        "matches": 2, "log_loss": 0.804719, "brier": 0.4425,
        "matches_with_odds": 2, "market_log_loss": 0.827979,
        "gap": -0.02326, "gap_margin": pytest.approx(0.220543, abs=2e-6),
        "minimum_reached": False,
    }


def test_the_gap_uses_only_matches_the_market_priced():
    """A surprise without odds counts for the model, and not in the comparison."""
    total = pf.totals([*EXAMPLE, scored("c", 0.05, None)])
    assert (total["matches"], total["matches_with_odds"]) == (3, 2)
    assert total["log_loss"] > 1.5
    assert total["gap"] == -0.02326


def test_one_match_has_no_margin():
    assert pf.totals(EXAMPLE[:1])["gap_margin"] is None


def test_too_few_matches_until_450_have_odds():
    lines = [scored(str(i)) for i in range(449)]
    assert not pf.totals([*lines, scored("no odds", market=None)])["minimum_reached"]
    assert pf.totals([*lines, scored("last")])["minimum_reached"]


# --- the route ----------------------------------------------------------------

LINES = [
    scored("a"), scored("b", model_version=NEW),
    scored("c", competition_id="ESP.LALIGA"),
    scored("d", competition_id="ESP.LALIGA", model_version=NEW),
    scored("e", competition_id="ESP.LALIGA", model_version=NEW),
]


def test_totals_by_competition_and_version(ask):
    body = ask(LINES).json()
    assert body["minimum_matches"] == 450
    assert body["total"]["matches"] == 5
    assert {r["competition_id"]: r["matches"] for r in body["by_competition"]} == {
        "ENG.PL": 2, "ESP.LALIGA": 3,
    }
    assert {r["model_version"]: r["matches"] for r in body["by_model_version"]} == {
        OLD: 2, NEW: 3,
    }


@pytest.mark.parametrize(("filters", "matches"), [
    ({"competition_id": "ESP.LALIGA"}, 3),
    ({"model_version": NEW}, 3),
    ({"competition_id": "ESP.LALIGA", "model_version": NEW}, 2),
])
def test_filters_narrow_every_total(ask, filters, matches):
    body = ask(LINES, **filters).json()
    assert body["total"]["matches"] == matches
    assert sum(r["matches"] for r in body["by_competition"]) == matches
    assert sum(r["matches"] for r in body["by_model_version"]) == matches
    assert body["filters"] == {"competition_id": None, "model_version": None, **filters}
    # The API's own label, which must not look like the filter.
    assert body["model_version"].startswith("elo-poisson")


def test_corrected_and_withdrawn_scores(ask):
    lines = [
        scored("a", 0.1), scored("b"),
        scored("a", 0.5),
        {"fixture_id": "b", "competition_id": "ENG.PL", "withdrawn": True},
    ]
    total = ask(lines).json()["total"]
    assert (total["matches"], total["log_loss"]) == (1, 0.693147)


def test_no_single_match_is_returned(ask):
    assert "fixture_id" not in ask(LINES).text


@pytest.mark.parametrize("filters", [
    {}, {"competition_id": "UEFA.UCL"}, {"model_version": UNSCORED},
])
def test_nothing_scored_is_zero_matches_and_no_marks(ask, filters):
    response = ask(LINES if filters else [], **filters)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == {
        "matches": 0, "log_loss": None, "brier": None, "matches_with_odds": 0,
        "market_log_loss": None, "gap": None, "gap_margin": None, "minimum_reached": False,
    }
    assert body["by_competition"] == body["by_model_version"] == []


# --- bad input ----------------------------------------------------------------

@pytest.mark.parametrize(("params", "status"), [
    ({"competition_id": "ENG.NOPE"}, 404),
    ({"model_version": "statpitch-never"}, 404),
    ({"competition_id": ""}, 422),
    ({"model_version": ""}, 422),
    ({"competition_id": "x" * 41}, 422),
    ({"model_version": "x" * 81}, 422),
    ({"competition": "ENG.PL"}, 422),
])
def test_bad_input_is_rejected(ask, params, status):
    assert ask(LINES, **params).status_code == status


@pytest.mark.parametrize("damaged", [
    '{"fixture_id": "a", "comp',
    '{"fixture_id": "a"}\n',
])
def test_a_damaged_file_only_takes_this_route_down(ask, damaged):
    assert ask(damaged).status_code == 503
    assert ask(damaged, "/health").json()["status"] == "ok"
    assert ask(damaged, "/predict/ENG.PL/Arsenal/Chelsea").status_code == 200


def test_reading_scores_needs_none_of_the_download_code():
    """The deployed API doesn't install `requests`."""
    probe = "import sys, statpitch.data.performance; print('requests' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --- picks ---------------------------------------------------------------------

def pick(
    fixture, gain: float | None = 0.02, evidence="proven", won=True, odds=3.0,
    competition="ENG.PL",
):
    """One pick at a fair 50%. `gain` None means it isn't settled yet."""
    entry = clv.flag(
        fixture_id=fixture, competition_id=competition, selection="1x2_home",
        market_family="1x2", odds_taken=odds, price_source=clv.PriceSource.BEST,
        p_model=0.5, q_fair=0.5, grade="C", stake_fraction=0.0, kelly_lambda=0.25,
        w=0.0, config_version="test", evidence=clv.Evidence(evidence), shown=False,
    )
    if gain is not None:
        clv.settle(
            entry, odds_closing=2.0, closing_price_source=clv.PriceSource.BEST,
            result=clv.Result.WON if won else clv.Result.LOST,
            q_fair_closing=0.5 * (1 + gain),
        )
    return entry


def test_a_gain_worked_out_by_hand():
    """Gains of 4%, 1% and 1% on three matches: 2% on average, and a standard
    error of 1%, so a margin of 2%. One win at 3.00 and two losses return 0."""
    total = pf.pick_totals([
        pick("a", 0.04), pick("b", 0.01, won=False), pick("c", 0.01, won=False),
        pick("d", None),
    ])
    assert total == {
        "picks": 4, "settled": 3, "without_closing_price": 0,
        "average_gain": 0.02, "gain_margin": 0.02,
        "profit_units": 0.0, "average_return": 0.0, "minimum_reached": False,
    }


def test_two_picks_on_one_match_are_not_independent():
    """Two copies of each match say no more than one, so the margin must not shrink."""
    gains = {"a": 0.04, "b": 0.01, "c": 0.01}
    single = pf.pick_totals([pick(f, g) for f, g in gains.items()])
    double = pf.pick_totals([pick(f, g) for f, g in gains.items() for _ in range(2)])
    assert double["gain_margin"] == single["gain_margin"]
    assert pf.pick_totals([pick("a"), pick("a")])["gain_margin"] is None


def test_too_few_picks_until_1000_are_settled():
    settled = [pick(str(i)) for i in range(999)]
    assert not pf.pick_totals([*settled, pick("open", None)])["minimum_reached"]
    assert pf.pick_totals([*settled, pick("last")])["minimum_reached"]


def test_the_two_labels_are_never_added_together():
    with pytest.raises(ValueError, match="must not be added"):
        pf.pick_totals([pick("a"), pick("b", evidence="experimental")])


@pytest.fixture
def picks(tmp_path):
    ledger = clv.BetLedger(tmp_path / "ledger.jsonl", read_only=False)
    for entry in (
        pick("a", 0.04), pick("b", 0.02, competition="ESP.LALIGA"),
        pick("c", -0.05, "experimental", competition="POR.PRIMEIRA"),
        pick("d", 0.90, "legacy"),
    ):
        ledger.append(entry)


def test_the_route_reports_each_label_and_no_sum(ask, picks):
    body = ask([]).json()["picks"]
    assert set(body) == {"minimum_picks", "proven", "experimental", "by_competition"}
    assert (body["proven"]["picks"], body["proven"]["average_gain"]) == (2, 0.03)
    assert (body["experimental"]["picks"], body["experimental"]["average_gain"]) == (1, -0.05)
    assert [(r["competition_id"], r["evidence"], r["picks"]) for r in body["by_competition"]] == [
        ("ENG.PL", "proven", 1), ("ESP.LALIGA", "proven", 1),
        ("POR.PRIMEIRA", "experimental", 1),
    ]


def test_pick_filters(ask, picks):
    body = ask([], competition_id="ESP.LALIGA").json()["picks"]
    assert (body["proven"]["picks"], body["experimental"]["picks"]) == (1, 0)
    assert ask([], model_version=OLD).json()["picks"] is None


def test_no_picks_is_zero_and_no_marks(ask):
    assert ask([]).json()["picks"]["proven"] == {
        "picks": 0, "settled": 0, "without_closing_price": 0,
        "average_gain": None, "gain_margin": None,
        "profit_units": None, "average_return": None, "minimum_reached": False,
    }


def test_a_damaged_ledger_is_an_error_and_not_zero_picks(ask, tmp_path):
    (tmp_path / "ledger.jsonl").write_text("{broken\n", encoding="utf-8")
    assert ask([]).status_code == 503


def test_the_clv_report_counts_only_proven_picks(ask, picks):
    body = ask([], "/clv/report").json()
    assert (body["n"], body["mean_clv"]) == (2, 0.03)
