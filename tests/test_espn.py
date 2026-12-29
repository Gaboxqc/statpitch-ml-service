"""Cup matches from ESPN. Offline: `data/espn/matches.json` holds real replies,
cut down to the fields we read, and each test breaks them in one way."""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from statpitch.data import espn
from statpitch.data.http import FetchError

SAVED = json.loads(
    (Path(__file__).parent / "data" / "espn" / "matches.json").read_text(encoding="utf-8")
)


class FakeSession:
    """Answers each month with the given matches, the first month only."""

    def __init__(self, *events, body: bytes | None = None, league: str = "uefa.champions"):
        self.body = body or json.dumps(
            {"leagues": [{"slug": league}], "events": list(events)}
        ).encode()
        self.urls: list[str] = []

    def get_bytes(self, url, *, cache):
        assert cache is False, "a stale list would pass for a fresh one"
        self.urls.append(url)
        return self.body


@pytest.fixture(scope="module")
def clubs():
    return espn.Clubs()


@pytest.fixture
def event():
    """A copy of a saved match, safe to change."""
    return lambda name: copy.deepcopy(SAVED[name])


def sides(event):
    return event["competitions"][0]["competitors"]


def read(clubs, *events, competition_id="UEFA.UCL"):
    session = FakeSession(*events, league=espn.LEAGUES[competition_id])
    day = date(2026, 12, 1)
    return espn.read(competition_id, day, day, session=session, clubs=clubs)


def goals(row):
    return int(row["home_goals"]), int(row["away_goals"])


# --- matches to come ----------------------------------------------------------

def test_a_match_to_come(clubs, event):
    reading = read(clubs, event("to_come"), competition_id="GER.DFB_POKAL")
    assert reading.played.empty and reading.left_out == []
    row = reading.scheduled.iloc[0]
    assert row["fixture_id"] == (
        "GER.DFB_POKAL|2026-2027|quarter_final|Eintracht Frankfurt|SC Freiburg"
    )
    assert row["kickoff_utc"] == "2027-02-02T19:45:00+00:00"
    assert (row["date"], row["kickoff"]) == (pd.Timestamp(2027, 2, 2), "19:45")
    assert row["format"] == "single_leg_knockout"
    assert row["api_event_id"] == "401942272"


def test_a_day_without_an_hour_has_no_kickoff(clubs, event):
    """ESPN sends midnight then, which would look like a real time."""
    match = event("to_come")
    match["competitions"][0]["timeValid"] = False
    row = read(clubs, match, competition_id="GER.DFB_POKAL").scheduled.iloc[0]
    assert row["kickoff"] is None and row["kickoff_utc"] is None
    assert not row["date_confirmed"]


def test_the_same_clubs_in_two_rounds_are_two_matches(clubs, event):
    first, second = event("to_come"), event("to_come")
    first["season"]["slug"], first["id"] = "first-round", "1"
    reading = read(clubs, first, second, competition_id="GER.DFB_POKAL")
    assert reading.scheduled["fixture_id"].nunique() == 2


def test_a_match_sent_twice_is_listed_once(clubs, event):
    reading = read(clubs, event("to_come"), event("to_come"), competition_id="GER.DFB_POKAL")
    assert len(reading.scheduled) == 1


def test_a_conference_league_match(clubs, event):
    """In an id the clubs keep ESPN's names, whatever we call them elsewhere."""
    reading = read(clubs, event("conference_league"), competition_id="UEFA.UECL")
    assert reading.left_out == []
    row = reading.played.iloc[0]
    assert goals(row) == (3, 0)
    assert row["fixture_id"] == "UEFA.UECL|2026-2027|league_phase|F.C. København|Braga"
    assert row["format"] == "swiss_league_phase"


# --- the score after 90 minutes -----------------------------------------------

def test_a_match_that_ended_after_90_minutes(clubs, event):
    row = read(clubs, event("full_time")).played.iloc[0]
    assert goals(row) == (0, 1)
    assert pd.isna(row["home_goals_aet"]) and not row["went_to_extra_time"]
    assert row["match_id"] == "UEFA.UCL|2026-09-09|league_phase|Napoli|Arsenal"
    assert row["fixture_id"] == "UEFA.UCL|2026-2027|league_phase|Napoli|Arsenal"


def test_full_time_does_not_wait_for_the_list_of_goals(clubs, event):
    match = event("full_time")
    match["competitions"][0]["details"] = []
    assert goals(read(clubs, match).played.iloc[0]) == (0, 1)


def test_goals_in_extra_time_do_not_count(clubs, event):
    """Leverkusen 3-3 Leipzig, 4-5 after extra time."""
    row = read(clubs, event("extra_time"), competition_id="GER.DFB_POKAL").played.iloc[0]
    assert goals(row) == (3, 3)
    assert (row["home_goals_aet"], row["away_goals_aet"]) == (4, 5)
    assert row["went_to_extra_time"] and not row["went_to_penalties"]


def test_a_goal_in_added_time_counts(clubs, event):
    """Inter 3-3 Barcelona in 90'+3', after 3-3 in the first leg; 4-3 at the end."""
    match = event("second_leg_extra_time")
    minutes = [d["clock"]["displayValue"] for d in match["competitions"][0]["details"]]
    assert "90'+3'" in minutes
    row = read(clubs, match).played.iloc[0]
    assert goals(row) == (3, 3)
    assert row["leg_number"] == 2


def test_the_shootout_is_not_part_of_the_score(clubs, event):
    row = read(clubs, event("final_on_penalties")).played.iloc[0]
    assert goals(row) == (1, 1)
    assert (row["home_pens"], row["away_pens"]) == (4, 3)
    assert row["neutral_venue"]


def _lose_a_goal(event):
    event["competitions"][0]["details"].pop(0)


def _move_a_late_goal_into_the_90_minutes(event):
    late = [d for d in event["competitions"][0]["details"]
            if int(d["clock"]["displayValue"].split("'")[0]) > 90]
    late[0]["clock"]["displayValue"] = "89'"


def _hide_a_minute(event):
    event["competitions"][0]["details"][0]["clock"]["displayValue"] = ""


@pytest.mark.parametrize(("change", "reason"), [
    (_lose_a_goal, "add up"),
    (_move_a_late_goal_into_the_90_minutes, "not level"),
    (_hide_a_minute, "without a minute"),
])
def test_an_extra_time_score_that_cannot_be_checked_is_left_out(clubs, event, change, reason):
    match = event("extra_time")
    change(match)
    reading = read(clubs, match, competition_id="GER.DFB_POKAL")
    assert reading.played.empty
    assert len(reading.left_out) == 1 and reason in reading.left_out[0]


# --- one bad match ------------------------------------------------------------

def _set(event, path, value):
    *way, last = path
    for step in way:
        event = event[step]
    event[last] = value


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("competitions", 0, "competitors", 0, "team", "displayName"), "FC Nobody", "unknown club"),
    (("season", "slug"), "group-stage", "unknown round"),
    (("season", "year"), 2025, "doesn't fit the date"),
    (("season",), None, "expected shape"),
    (("date",), "soon", "expected shape"),
    (("date",), "2026-09-09T19:00", "no usable kickoff"),
    (("status", "type", "name"), "STATUS_POSTPONED", "STATUS_POSTPONED"),
    (("status", "type", "name"), "STATUS_ABANDONED", "STATUS_ABANDONED"),
    (("competitions",), [], "expected shape"),
    (("competitions", 0, "competitors", 0, "homeAway"), "away", "one home and one away"),
    (("competitions", 0, "competitors", 0, "score"), "", "score ''"),
    (("competitions", 0, "competitors", 0, "score"), "1.5", "score '1.5'"),
    (("competitions", 0, "competitors", 0, "score"), None, "score None"),
    (("competitions", 0, "competitors", 0, "team", "displayName"), "Arsenal", "same club"),
])
def test_a_bad_match_is_left_out_with_its_reason_and_the_rest_stays(
    clubs, event, path, value, reason
):
    bad, good = event("full_time"), event("final_on_penalties")
    _set(bad, path, value)
    reading = read(clubs, bad, good)
    assert list(reading.played["home_team"]) == ["Paris Saint-Germain"]
    assert reading.scheduled.empty
    assert len(reading.left_out) == 1 and reason in reading.left_out[0]
    assert reading.seen == {bad["id"], good["id"]}


@pytest.mark.parametrize("junk", [None, 3, "match", [], {}])
def test_junk_among_the_matches_is_reported(clubs, event, junk):
    reading = read(clubs, junk, event("full_time"))
    assert len(reading.played) == 1 and len(reading.left_out) == 1


def test_a_match_being_played_is_neither_listed_nor_reported(clubs, event):
    match = event("full_time")
    match["status"]["type"] = {"name": "STATUS_FIRST_HALF", "state": "in"}
    reading = read(clubs, match)
    assert reading.played.empty and reading.scheduled.empty and reading.left_out == []


# --- a reply that can't be used -----------------------------------------------

@pytest.mark.parametrize("body", [
    b"<html>Access denied</html>", b"[]", b"null", b"{}",
    b'{"events": []}',
    b'{"events": {}, "leagues": [{"slug": "uefa.champions"}]}',
    b'{"events": [], "leagues": [{"slug": "eng.1"}]}',
    json.dumps({"leagues": [{"slug": "uefa.champions"}], "events": [{}] * 500}).encode(),
])
def test_a_reply_that_is_not_the_whole_scoreboard_is_an_error(clubs, body):
    day = date(2026, 12, 1)
    with pytest.raises(espn.EspnError):
        espn.read("UEFA.UCL", day, day, session=FakeSession(body=body), clubs=clubs)


def test_one_failed_month_fails_the_reading(clubs):
    class Fails(FakeSession):
        def get_bytes(self, url, *, cache):
            if "202701" in url:
                raise FetchError("down")
            return super().get_bytes(url, cache=cache)

    with pytest.raises(FetchError):
        espn.read("UEFA.UCL", date(2026, 12, 1), date(2027, 1, 2), session=Fails(), clubs=clubs)


def test_an_empty_month_is_normal(clubs):
    reading = read(clubs)
    assert reading.scheduled.empty and reading.played.empty and reading.left_out == []


def test_it_asks_month_by_month(clubs):
    session = FakeSession()
    espn.read("UEFA.UCL", date(2026, 12, 30), date(2027, 2, 1), session=session, clubs=clubs)
    assert [url.split("dates=")[1][:6] for url in session.urls] == ["202612", "202701", "202702"]


# --- club names ---------------------------------------------------------------

@pytest.mark.parametrize(("name", "ours"), [
    ("Internazionale", "Inter"), ("Paris Saint-Germain", "Paris SG"),
    ("Sporting CP", "Sporting"), ("FC Cologne", "Koeln"), ("Bodo/Glimt", "Bodoe Glimt"),
    # Club Elo's "Ararat" is another club.
    ("Ararat-Armenia", "Ararat-Armenia"),
])
def test_names_lead_to_the_club_our_history_is_under(clubs, name, ours):
    clubs.check(name)
    assert clubs.index.canonical(name) == ours
