"""The checker of written explanations (R6): invented facts must not reach a reader.

`data/explanations.json` holds real texts by the AI models of task 24, with the facts
each was given. The last 99 right ones are newer than the checker, which was tried on
them. The wrong ones are kept because all their numbers and clubs are right.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import re
from pathlib import Path

import pytest

from statpitch.models import explanation as ex
from statpitch.models import match_facts as mf

SAVED = json.loads(
    (Path(__file__).parent / "data" / "explanations.json").read_text(encoding="utf-8")
)
OTHER_SIDE: dict[str, mf.Side] = {"home": "away", "away": "home"}


def _facts(raw: dict) -> mf.MatchFacts:
    reasons = tuple(mf.Reason(**reason) for reason in raw["reasons"])
    return mf.MatchFacts(**{**raw, "reasons": reasons})


RIGHT = [(row["text"], _facts(row["facts"])) for row in SAVED["right"]]
WRONG = [(row["text"], _facts(row["facts"])) for row in SAVED["wrong"]]

UNITED = mf.MatchFacts(
    fixture_id="ENG.PL|2026-2027|Manchester United FC|Sunderland AFC",
    competition="Premier League", home="Manchester United", away="Sunderland",
    home_win=58, draw=23, away_win=19, favourite="home", home_goals=1.9, away_goals=1.0,
    reasons=(
        mf.Reason("goals", "home", 0.3), mf.Reason("home_advantage", "home", 0.2),
        mf.Reason("odds", "away", 0.1),
    ),
)
TEXT = (
    "Manchester United are the favourites with a 58% chance to win, compared to 19% for "
    "Sunderland and 23% for a draw. The record of goals scored and conceded in past matches "
    "and playing at home are in favour of Manchester United. Bookmakers' closing odds in past "
    "matches favour Sunderland."
)

NUMBERS = [
    ("58%", "85%"), ("58%", "59%"), ("58%", "5%"), ("58%", "158%"), ("58%", "58.5%"),
    ("58%", "0.58"), ("58%", "58"), ("58%", "fifty-eight percent"), ("58%", "two in three"),
    ("58%", "1/2"), ("58%", "５８%"), ("58%", "٥٨%"), ("58%", "58-60%"),
    # Real chances, given to someone else.
    ("58%", "19%"), ("58%", "23%"), ("19% for", "23% for"), ("23% for", "19% for"),
    ("19% for Sunderland and 23%", "23% for Sunderland and 19%"),
    ("past matches and", "the last 10 matches and"),
    ("past matches and", "past matches since 2019 and"),
    ("past matches and", "past matches, 1.9 to 1.0, and"),
    ("past matches and", "the past three matches and"),
    ("past matches and", "past matches, twice as many, and"),
    ("favour Sunderland", "favour Sunderland at 2.10"),
    ("favour Sunderland", "favour 3rd Sunderland"),
]
NAMES = [
    ("Manchester United are", f"{club} are") for club in (
        "Manchester City", "Newcastle United", "Leeds United", "Arsenal", "Real Madrid",
        "Man United", "Man Utd", "Manchester", "United", "The Red Devils", "manchester united",
        "MANCHESTER UNITED", "Manchester Unlted", "Manchester  United", "FC Manchester United",
        "Manchester United FC", "Manchester United II", "Manchester United Women",
        "1. FC Köln", "Schalke 04", "Twente '65", "Beşiktaş", "İstanbul Başakşehir",
    )
] + [
    ("favour Sunderland.", ending) for ending in (
        "favour Sunderland and Arsenal.", "favour Sunderland and arsenal.",
        "favour Sunderland City.", "favour Arsenal.", "favour Sunderland's Chelsea.",
        "favour Sunderland. Chelsea have the advantage of playing at home.",
        "favour Sunderland, as at Old Trafford.", "favour Sunderland and Bruno Fernandes.",
        "favour Sunderland in the FA Cup.", "favour Sunderland, the club from England.",
    )
]
CLAIMS = [
    ("favour Sunderland.", ending) for ending in (
        "favour Sunderland, who are in great form.", "favour Sunderland, but injuries don't.",
        "favour Sunderland. Manchester United will win.",
        "favour Sunderland. Manchester United win.", "favour Sunderland. A win is guaranteed.",
        "favour Sunderland. It is a good bet.", "favour Sunderland. All points favour Sunderland.",
        "favour Sunderland. Sunderland have the advantage.",
        "favour Sunderland. There is no chance for Sunderland.",
        "favour Sunderland. Sunderland are the clear favourites.",
        "favour Sunderland. There is no clear favourite.",
        "favour Sunderland. Sunderland have the highest chance.",
        "favour Sunderland. Sunderland have a clear chance.",
        "favour Sunderland. The model sees only a draw.",
        "favour Sunderland. Sunderland are clear of Manchester United.",
        "favour Sunderland. The Club Elo rating supports Sunderland.",
        "favour Sunderland. The only point in favour of Manchester United is playing at home.",
        "favour Manchester United.", "are against Sunderland.", "favour both.",
        "favour Sunderland <b>most</b>.", "favour Sunderland\u200b.", "favour Sunderland.\n\nNote.",
        "favour Sunderland \ue000.", "favour",
    )
] + [
    ("Bookmakers' closing odds in past matches", "Bookmakers' closing odds"),
    ("Bookmakers' closing odds in past matches", "Shots on target in past matches"),
    ("Manchester United are the favourites", "Sunderland are the favourites"),
    ("Manchester United are the favourites", "The favourites are Manchester United"),
    # Right for the club beside it, wrong for the other.
    ("19% for Sunderland", "Manchester United and Sunderland both at 19%"),
    ("with a 58%", "with Sunderland and Manchester United both having a 58%"),
]


def test_the_text_the_invented_facts_go_into_is_right():
    assert ex.problems(TEXT, UNITED) == []


def test_there_are_enough_invented_numbers_and_clubs():
    """Requirement R6 asks for at least 50 of them."""
    assert len({*NUMBERS, *NAMES}) >= 50


@pytest.mark.parametrize(("right", "invented"), [*NUMBERS, *NAMES, *CLAIMS])
def test_an_invented_fact_is_caught(right, invented):
    assert right in TEXT
    assert ex.problems(TEXT.replace(right, invented, 1), UNITED)


def test_real_texts_pass():
    assert [(text, ex.problems(text, facts)) for text, facts in RIGHT
            if ex.problems(text, facts)] == []


def test_two_clubs_may_share_a_chance():
    level = dataclasses.replace(UNITED, home_win=38, draw=24, away_win=38, favourite="neither")
    text = (
        "There is no clear favourite, with Manchester United and Sunderland both having a "
        "38% chance of winning."
    )
    assert ex.problems(text, level) == []
    assert ex.problems(text, dataclasses.replace(level, home_win=39))


def test_real_texts_that_turn_a_reason_around_are_caught():
    assert [text for text, facts in WRONG if not ex.problems(text, facts)] == []


def test_every_other_percentage_is_caught():
    for text, facts in RIGHT[::8]:
        for number in re.finditer(r"\d+(?=%)", text):
            for value in set(range(101)) - {int(number[0])}:
                changed = f"{text[:number.start()]}{value}{text[number.end():]}"
                assert ex.problems(changed, facts), changed


def test_every_other_club_is_caught():
    clubs = sorted({club for _, facts in RIGHT for club in (facts.home, facts.away)})
    assert len(clubs) > 100
    for text, facts in RIGHT[::8]:
        for mine, other in itertools.product((facts.home, facts.away), clubs):
            if other not in (facts.home, facts.away) and mine in text:
                changed = text.replace(mine, other, 1)
                assert ex.problems(changed, facts), changed


def test_a_reason_or_favourite_that_changes_side_is_caught():
    for text, facts in RIGHT:
        for favourite in {"home", "away", "neither"} - {facts.favourite}:
            assert ex.problems(text, dataclasses.replace(facts, favourite=favourite)), text
        turned = tuple(
            dataclasses.replace(r, favours=OTHER_SIDE[r.favours]) for r in facts.reasons
        )
        assert ex.problems(text, dataclasses.replace(facts, reasons=turned)), text


@pytest.mark.parametrize("text", [
    "", ".", "Manchester United are the favourites.", TEXT.removesuffix("."),
    TEXT + " " + TEXT + " " + TEXT,
])
def test_an_empty_unfinished_or_endless_text_is_refused(text):
    assert ex.problems(text, UNITED)


def test_an_apostrophe_or_accent_may_be_written_either_way():
    facts = dataclasses.replace(UNITED, away="Beşiktaş")
    text = TEXT.replace("Sunderland", "Bes\u0327iktas\u0327").replace("'", "’")
    assert ex.problems(text, facts) == []


# --- the template ---------------------------------------------------------


def test_the_template_with_a_favourite():
    assert ex.template(UNITED) == (
        "The model makes Manchester United the favourite: 58% to win, against 19% for "
        "Sunderland and 23% for a draw. The record of goals scored and conceded in past "
        "matches and playing at home both favour Manchester United. Bookmakers' closing odds "
        "in past matches favour Sunderland."
    )


def test_the_template_without_a_favourite_or_reasons():
    facts = dataclasses.replace(UNITED, favourite="neither", reasons=())
    assert ex.template(facts) == (
        "The model sees no clear favourite: 58% for Manchester United, 19% for Sunderland "
        "and 23% for a draw."
    )


@pytest.mark.parametrize(("home", "away"), [
    ("Manchester United", "Sunderland"), ("1. FSV Mainz 05", "TSG 1899 Hoffenheim"),
    ("Barcelona", "Espanyol de Barcelona"), ("Twente '65", "İstanbul Başakşehir"),
    ("Brighton & Hove Albion", "Paris Saint-Germain"),
])
def test_the_template_passes_the_checker_whatever_the_facts(home, away):
    signals = [r for n in range(4) for r in itertools.combinations(mf.WORDS, n)]
    for chosen in signals:
        for sides in itertools.product(("home", "away"), repeat=len(chosen)):
            for favourite in ("home", "away", "neither"):
                facts = dataclasses.replace(
                    UNITED, home=home, away=away, favourite=favourite,
                    reasons=tuple(
                        mf.Reason(s, side, 0.1) for s, side in zip(chosen, sides, strict=True)
                    ),
                )
                assert ex.problems(ex.template(facts), facts) == []
