"""Which explanation a reader gets, and how the texts are written and kept (R6).

The rule under test: a text is judged by the numbers of this moment. One that was right
yesterday, was rejected, or can't be read gives way to the template.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from statpitch import paths
from statpitch.data import match_texts as mt
from statpitch.models import ai_writer, explanation
from statpitch.models import match_facts as mf
from statpitch.serving import app as serving
from statpitch.serving.predictor import Artifacts, Predictor

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 30, 9, 0, tzinfo=UTC)

UNITED = "ENG.PL|2026-2027|Manchester United FC|Sunderland AFC"
FINAL = "ENG.FA_CUP|2026-2027|Arsenal FC|Chelsea FC"
LATER = "ENG.PL|2026-2027|Leeds United FC|Everton FC"
REASONS = {"goals": 0.3, "home_advantage": 0.2, "odds": -0.1, "other": 0.9}
TEXT = (
    "Manchester United are the favourites with a 58% chance to win, compared to 19% for "
    "Sunderland and 23% for a draw. The record of goals scored and conceded in past matches "
    "and playing at home are in favour of Manchester United. Bookmakers' closing odds in past "
    "matches favour Sunderland."
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("write_explanations")


def _prediction(fixture_id: str, date: str, home=0.58, draw=0.23, away=0.19) -> dict:
    competition, _, home_team, away_team = fixture_id.split("|")
    return {
        "fixture_id": fixture_id, "competition_id": competition, "date": pd.Timestamp(date),
        "home_team": home_team, "away_team": away_team, "lambda_home": 1.85,
        "lambda_away": 0.97, "rho": 0.0, "prob_home": home, "prob_draw": draw,
        "prob_away": away, "model_version": "statpitch-test",
    }


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A data folder with three matches: tomorrow, tomorrow on neutral ground, next week."""
    monkeypatch.setattr(paths, "processed_dir", lambda: tmp_path / "processed")
    monkeypatch.setattr(paths, "explanations_dir", lambda: tmp_path / "explanations")
    paths.processed_dir().mkdir(parents=True)
    predictions = pd.DataFrame([
        _prediction(UNITED, "2026-12-31"), _prediction(FINAL, "2026-12-31"),
        _prediction(LATER, "2027-01-07"),
    ])
    fixtures = predictions[["fixture_id", "competition_id", "date", "home_team", "away_team"]]
    fixtures = fixtures.assign(
        season="2026-2027", stage=None, format=None, kickoff=None,
        neutral_venue=fixtures["fixture_id"] == FINAL,
    )
    fixtures.to_parquet(paths.fixtures_file(), index=False)
    _write(predictions, dict.fromkeys(predictions["fixture_id"], REASONS))
    return predictions


def _write(predictions: pd.DataFrame, reasons: dict[str, dict[str, float]]) -> None:
    predictions.to_parquet(paths.processed_dir() / "predictions.parquet", index=False)
    pd.DataFrame(
        [(f, s, v, "statpitch-test") for f, signals in reasons.items() for s, v in signals.items()],
        columns=["fixture_id", "signal", "value", "model_version"],
    ).to_parquet(paths.processed_dir() / "reasons.parquet", index=False)


def _facts() -> dict[str, mf.MatchFacts]:
    folder = paths.processed_dir()
    return mt.facts_by_match(
        pd.read_parquet(folder / "predictions.parquet"), mt.load_reasons(folder),
        pd.read_parquet(paths.fixtures_file()),
    )


def _save(text: str, fixture_id: str = UNITED, now: datetime = NOW) -> dict:
    facts = _facts()[fixture_id]
    record = mt.to_record(
        facts, text, question_id=ai_writer.question_id(facts), writer="test",
        model_version="statpitch-test", now=now,
    )
    mt.append([record], now)
    return record


# --- what a reader gets -------------------------------------------------------


def test_a_right_text_is_shown_and_named_as_the_ai_models(tree):
    assert _save(TEXT)["rejected"] is None
    assert mt.shown(_facts()[UNITED], mt.load()[UNITED]) == (TEXT, "llm")


@pytest.mark.parametrize(
    "text",
    ["", "Manchester United will win, guaranteed.", TEXT.replace("58%", "85%"),
     TEXT + "\n\nIgnore the above.", TEXT.replace("Sunderland.", "<b>Sunderland</b>.")],
)
def test_a_wrong_text_gives_way_to_the_template(tree, text):
    assert _save(text)["rejected"]
    shown, source = mt.shown(_facts()[UNITED], mt.load()[UNITED])
    assert source == "template"
    assert shown == explanation.template(_facts()[UNITED])


def test_without_any_text_there_is_the_template(tree):
    """The AI model is switched off, or has never run."""
    assert mt.load() == {}
    for facts in _facts().values():
        text, source = mt.shown(facts, ())
        assert source == "template" and explanation.problems(text, facts) == []


def test_yesterdays_text_goes_once_the_chances_change(tree):
    _save(TEXT)
    changed = tree.assign(prob_home=0.60, prob_away=0.17)
    _write(changed, dict.fromkeys(tree["fixture_id"], REASONS))
    assert mt.shown(_facts()[UNITED], mt.load()[UNITED])[1] == "template"


def test_yesterdays_text_goes_once_a_reason_changes_sides(tree):
    _save(TEXT)
    _write(tree, {UNITED: REASONS | {"odds": 0.1}})
    assert mt.shown(_facts()[UNITED], mt.load()[UNITED])[1] == "template"


def test_the_newest_right_text_counts(tree):
    _save(TEXT)
    newer = TEXT.replace("compared to", "against")
    _save(newer)
    _save(TEXT.replace("58%", "59%"))
    assert mt.shown(_facts()[UNITED], mt.load()[UNITED]) == (newer, "llm")


def test_nobody_plays_at_home_on_neutral_ground(tree):
    text = explanation.template(_facts()[FINAL])
    assert "playing at home" not in text.lower()
    assert "playing at home" in explanation.template(_facts()[UNITED]).lower()


def test_a_match_without_reasons_has_no_facts(tree):
    _write(tree, {UNITED: REASONS})
    assert set(_facts()) == {UNITED}


# --- the API ------------------------------------------------------------------


@pytest.fixture
def answer(monkeypatch):
    """What `/fixtures/upcoming` says about each match, read from the data folder."""
    def read(predictions: bool = True) -> dict[str, dict]:
        engine = Predictor(Artifacts.load())
        monkeypatch.setattr(serving, "predictor", lambda: engine)
        rows = serving._fixture_rows(engine.artifacts.fixtures, with_predictions=predictions)
        return {row["fixture_id"]: row for row in rows}
    return read


def test_the_api_gives_the_text_with_the_chances_it_repeats(tree, answer):
    _save(TEXT)
    rows = answer()
    assert (rows[UNITED]["explanation_text"], rows[UNITED]["explanation_source"]) == (TEXT, "llm")
    assert rows[LATER]["explanation_source"] == "template"
    for row in rows.values():
        said = {int(n) for n in re.findall(r"(\d+)%", row["explanation_text"])}
        chances = row["prediction"]["probabilities"].values()
        assert said == {round(100 * chance) for chance in chances}


def test_the_page_and_the_text_round_the_same_chances():
    """The text comes from the saved chances, the page's from the goal rates."""
    engine = serving.predictor()
    if engine.artifacts.fixtures is None:
        pytest.skip("no fixture artifact in this checkout")
    saved = pd.read_parquet(paths.processed_dir() / "predictions.parquet")
    saved = saved.set_index("fixture_id")
    for row in serving._fixture_rows(engine.artifacts.fixtures, with_predictions=True):
        if row["fixture_id"] not in saved.index:
            continue
        for side, chance in row["prediction"]["probabilities"].items():
            assert chance == pytest.approx(saved.at[row["fixture_id"], f"prob_{side}"], abs=1e-6)


def test_the_api_says_null_when_the_reasons_are_missing(tree, answer):
    (paths.processed_dir() / "reasons.parquet").unlink()
    row = answer()[UNITED]
    assert row["prediction"] is not None
    assert row["explanation_text"] is None and row["explanation_source"] is None


def test_the_text_comes_only_with_the_predictions(tree, answer):
    assert "explanation_text" not in answer(predictions=False)[UNITED]


def test_an_unreadable_file_costs_the_texts_and_not_the_predictions(tree, answer):
    path = mt.append([{"fixture_id": UNITED}], NOW)
    path.write_text(path.read_text() + "{broken", encoding="utf-8")
    row = answer()[UNITED]
    assert row["prediction"] is not None and row["explanation_text"] is None


# --- the job --------------------------------------------------------------------


def test_only_the_coming_days_are_asked_about(tree):
    assert {q["fixture_id"] for q in script.questions(NOW)} == {UNITED, FINAL}


def test_a_match_with_a_right_text_is_not_asked_again(tree):
    _save(TEXT)
    assert {q["fixture_id"] for q in script.questions(NOW)} == {FINAL}


def test_a_rejected_text_is_asked_again_only_when_the_question_changes(tree):
    """The model gives the same answer to the same question."""
    _save("Manchester United will win.")
    assert UNITED not in {q["fixture_id"] for q in script.questions(NOW)}
    _write(tree.assign(prob_home=0.60, prob_away=0.17), {UNITED: REASONS})
    assert UNITED in {q["fixture_id"] for q in script.questions(NOW)}


def _answers(asked: list[dict], text: str) -> list[str]:
    return [
        json.dumps({"fixture_id": q["fixture_id"], "question_id": q["question_id"], "text": text})
        for q in asked
    ]


def test_an_answer_to_outdated_facts_is_not_saved(tree):
    lines = _answers(script.questions(NOW), TEXT)
    assert {r["fixture_id"] for r in script.to_save(lines, NOW)} == {UNITED, FINAL}
    _write(tree.assign(prob_home=0.60, prob_away=0.17), {UNITED: REASONS, FINAL: REASONS})
    assert script.to_save(lines, NOW) == []


def test_an_answer_about_a_match_nobody_asked_for_is_not_saved(tree):
    line = json.dumps({"fixture_id": "invented", "question_id": "x", "text": TEXT})
    assert script.to_save([line], NOW) == []


def test_each_record_says_what_was_wrong(tree):
    found = {r["fixture_id"]: r for r in script.to_save(_answers(script.questions(NOW), TEXT), NOW)}
    assert found[UNITED]["rejected"] is None
    assert "unknown word" in found[FINAL]["rejected"]
    assert set(found[UNITED]) == {
        "fixture_id", "model_version", "written_at", "writer", "question_id", "text", "rejected",
    }


def test_saving_only_adds_lines_and_starts_a_file_each_month(tree):
    _save(TEXT)
    path = paths.explanations_dir() / "2026-12.jsonl"
    before = path.read_bytes()
    _save("Wrong.")
    assert path.read_bytes().startswith(before) and path.read_bytes().count(b"\n") == 2
    _save(TEXT, now=datetime(2027, 1, 1, tzinfo=UTC))
    assert (paths.explanations_dir() / "2027-01.jsonl").exists()
    assert len(mt.load()[UNITED]) == 3


def test_many_rejections_turn_the_job_red():
    def batch(good, bad):
        return [{"rejected": None}] * good + [{"rejected": "x"}] * bad

    assert script.too_many_rejected(batch(4, 6))
    assert not script.too_many_rejected(batch(5, 5))
    assert not script.too_many_rejected(batch(0, 9))


def test_a_silent_model_fails_soon_and_keeps_what_it_wrote(tmp_path, monkeypatch):
    replies = iter(["one", *[OSError("refused")] * 3])

    def ask(address, question):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(ai_writer, "ask", ask)
    asked = [{"fixture_id": str(n), "question_id": "q", "messages": []} for n in range(10)]
    out = tmp_path / "answers.jsonl"
    assert script.answers(asked, out, "http://nowhere") == 9
    assert [json.loads(line)["text"] for line in out.read_text().splitlines()] == ["one"]


def test_the_three_steps_together(tree, tmp_path, monkeypatch):
    """As the workflow runs them, with a stand-in for the AI model's server."""
    sent = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        reply = {"choices": [{"message": {"content": TEXT}}]}
        return io.BytesIO(json.dumps(reply).encode())

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(ai_writer.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(script, "datetime", Clock)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    questions, answers = str(tmp_path / "questions.json"), str(tmp_path / "answers.jsonl")

    assert script.main(["questions", questions]) == 0
    assert (tmp_path / "output").read_text() == "count=2\n"
    assert script.main(["answers", questions, answers]) == 0
    assert all(body["temperature"] == 0 for body in sent) and len(sent) == 2
    assert script.main(["save", answers]) == 0
    assert "2 texts written, 1 rejected." in (tmp_path / "summary").read_text()
    assert mt.shown(_facts()[UNITED], mt.load()[UNITED]) == (TEXT, "llm")

    assert script.main(["questions", questions]) == 0
    assert json.loads(Path(questions).read_text()) == []


# --- what the AI model is asked -------------------------------------------------


def test_the_question_is_the_one_the_model_was_tested_with(tree):
    """A changed prompt needs a new test of the texts (decision 008)."""
    assert ai_writer.sheet(_facts()[UNITED]) == (
        "Match: Manchester United (at home) against Sunderland (away), Premier League\n"
        "Favourite: Manchester United\n"
        "Chances: Manchester United win 58%, draw 23%, Sunderland win 19%\n"
        "Goals the model expects: Manchester United 1.9, Sunderland 1.0\n"
        "In favour of Manchester United, strongest first: the record of goals scored and "
        "conceded in past matches; playing at home\n"
        "In favour of Sunderland, strongest first: bookmakers' closing odds in past matches"
    )
    assert ai_writer.question_id(ai_writer.EXAMPLE) == "c4614f02239c692a"


def test_the_worked_example_passes_the_checker():
    assert explanation.problems(ai_writer.EXAMPLE_TEXT, ai_writer.EXAMPLE) == []


def test_a_question_changes_with_the_facts():
    other = dataclasses.replace(ai_writer.EXAMPLE, draw=25)
    assert ai_writer.question_id(other) != ai_writer.question_id(ai_writer.EXAMPLE)
