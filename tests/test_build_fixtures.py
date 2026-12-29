"""Fixture-artifact assembly (`scripts/build_fixtures.py`).

The script concatenates three schedule sources, and the failure mode worth a
test is not that a source breaks — an empty frame is visible immediately — but
that two sources both succeed for one competition. The de-dup that was there
keyed on `fixture_id`, which is built from club names, and the sources spell
clubs differently: The Odds API writes "Galatasaray" where openfootball writes
"Galatasaray SK". Two disjoint id sets both survive, and the artifact carries
every Turkish fixture twice with no error anywhere.

That went from hypothetical to reachable when TUR.SUPERLIG was added. It has no
openfootball file for 2026-27, so it is served from the Odds API today and would
double the day openfootball publishes one.
"""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from statpitch.data import espn
from statpitch.data.http import FetchError
from statpitch.data.identity import ClubIndex


def _load():
    spec = importlib.util.spec_from_file_location(
        "build_fixtures", Path("scripts/build_fixtures.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bf = _load()


def _rows(*specs) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fixture_id": f"{cid}|{home}|{away}",
                "competition_id": cid,
                "source": source,
                "home_team": home,
                "away_team": away,
            }
            for cid, source, home, away in specs
        ]
    )


def test_a_single_source_competition_is_left_alone():
    frame = _rows(
        ("ENG.PL", "openfootball", "Arsenal FC", "Chelsea FC"),
        ("ENG.PL", "openfootball", "Everton FC", "Fulham FC"),
    )
    assert len(bf._one_source_per_competition(frame)) == 2


def test_two_sources_for_one_competition_collapse_to_the_better_one():
    """The names differ, so `fixture_id` cannot collapse these — only source can."""
    frame = _rows(
        ("TUR.SUPERLIG", "odds_api", "Galatasaray", "Besiktas"),
        ("TUR.SUPERLIG", "openfootball", "Galatasaray SK", "Besiktas JK"),
    )
    out = bf._one_source_per_competition(frame)
    assert list(out["source"]) == ["openfootball"]
    assert list(out["home_team"]) == ["Galatasaray SK"]


def test_openfootball_wins_over_odds_api_for_the_round_label():
    """Priority is by what the row carries, not by which source has more rows.

    The Odds API cannot supply a stage, so its rows are emitted with
    `stage_confirmed=false` and fall back to the competition default format.
    Preferring it because it happened to return more fixtures would trade a
    resolvable format for an unresolvable one.
    """
    frame = _rows(
        ("UEFA.UCL", "odds_api", "A", "B"),
        ("UEFA.UCL", "odds_api", "C", "D"),
        ("UEFA.UCL", "odds_api", "E", "F"),
        ("UEFA.UCL", "openfootball", "A FC", "B FC"),
    )
    assert set(bf._one_source_per_competition(frame)["source"]) == {"openfootball"}


def test_competitions_are_collapsed_independently_of_each_other():
    frame = _rows(
        ("ENG.PL", "openfootball", "Arsenal FC", "Chelsea FC"),
        ("TUR.SUPERLIG", "odds_api", "Galatasaray", "Besiktas"),
        ("UEFA.UCL", "odds_api", "AEK Athens", "LASK"),
    )
    out = bf._one_source_per_competition(frame)
    assert len(out) == 3
    assert set(out["competition_id"]) == {"ENG.PL", "TUR.SUPERLIG", "UEFA.UCL"}


def test_an_unknown_source_ranks_last_rather_than_crashing():
    """A source added later must not win by default just for being unlisted."""
    frame = _rows(
        ("ENG.PL", "some_new_source", "Arsenal", "Chelsea"),
        ("ENG.PL", "openfootball", "Arsenal FC", "Chelsea FC"),
    )
    assert list(bf._one_source_per_competition(frame)["source"]) == ["openfootball"]


def test_every_priority_entry_is_a_source_something_actually_emits():
    """A typo here would silently demote a real source to unknown-rank."""
    assert set(bf.SOURCE_PRIORITY) == {"espn", "openfootball", "odds_api"}


# --- the cups from ESPN -------------------------------------------------------

TODAY = date(2027, 1, 10)


def _tie(home: str, away: str, event_id: str, day: int = 19, **changes) -> dict:
    return {
        "fixture_id": f"UEFA.UCL|2026-2027|league_phase|{home}|{away}",
        "competition_id": "UEFA.UCL", "source": "espn",
        "home_team": home, "away_team": away, "api_event_id": event_id,
        "date": pd.Timestamp(2027, 1, day), "kickoff_utc": f"2027-01-{day}T20:00:00+00:00",
        **changes,
    }


INTER = _tie("Internazionale", "Liverpool", "1")
COMO = _tie("Como", "Paris Saint-Germain", "2")


@pytest.fixture
def cups(monkeypatch):
    """Runs the ESPN step. `answers` is a reading or an error per competition."""
    monkeypatch.setattr(espn, "Clubs", lambda: None)

    def go(previous: list[dict], **answers):
        def read(competition_id, first, last, *, session, clubs):
            answer = answers.get(competition_id.replace(".", "_"), espn.Reading())
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(espn, "read", read)
        out = bf._espn_cups(
            pd.DataFrame(previous), TODAY, date(2027, 1, 5), date(2027, 5, 10)
        )
        return [] if out.empty else sorted(out["api_event_id"])

    return go


def _reading(*ties: dict, seen: set[str] | None = None) -> espn.Reading:
    ids = {tie["api_event_id"] for tie in ties}
    return espn.Reading(scheduled=pd.DataFrame(ties), seen=ids | (seen or set()))


@pytest.mark.parametrize("error", [FetchError("down"), espn.EspnError("not a scoreboard")])
def test_a_failed_cup_keeps_its_last_matches_and_the_others_are_updated(cups, error):
    europa = _tie("Lyon", "Celtic", "9", competition_id="UEFA.UEL")
    assert cups([INTER, COMO], UEFA_UCL=error, UEFA_UEL=_reading(europa)) == ["1", "2", "9"]


def test_a_match_missing_from_a_shortened_reply_stays(cups, caplog):
    assert cups([INTER, COMO], UEFA_UCL=_reading(INTER)) == ["1", "2"]
    assert COMO["fixture_id"] in caplog.text


def test_a_match_that_was_played_or_postponed_leaves_the_list(cups):
    assert cups([INTER, COMO], UEFA_UCL=_reading(INTER, seen={"2"})) == ["1"]


def test_a_match_with_a_new_id_is_not_listed_twice(cups):
    renumbered = {**COMO, "api_event_id": "3"}
    assert cups([INTER, COMO], UEFA_UCL=_reading(INTER, renumbered)) == ["1", "3"]


def test_an_old_match_from_another_source_is_not_kept(cups):
    """The Odds API listed these cups before, under names we didn't recognise."""
    before = {**COMO, "source": "odds_api"}
    assert cups([before], UEFA_UCL=FetchError("down")) == []


def _named(cup: dict, listed: list[dict], previous: list[dict]) -> tuple[str, str]:
    row = bf._use_league_names(
        pd.DataFrame([cup]), pd.DataFrame(listed), pd.DataFrame(previous), ClubIndex.load()
    ).iloc[0]
    assert row["fixture_id"] == cup["fixture_id"], "a published id must never change"
    return row["home_team"], row["away_team"]


SERIE_A = {"competition_id": "ITA.SERIEA", "home_team": "FC Internazionale Milano",
           "away_team": "AS Roma"}


def test_a_club_is_shown_under_its_leagues_name():
    assert _named(INTER, [SERIE_A], []) == ("FC Internazionale Milano", "Liverpool")


def test_a_shown_name_stays_when_its_league_is_missing():
    before = {**INTER, "home_team": "FC Internazionale Milano"}
    assert _named(INTER, [], [before]) == ("FC Internazionale Milano", "Liverpool")


def test_a_name_from_another_cup_is_not_a_league_name():
    cup = {**SERIE_A, "competition_id": "ITA.COPPA_ITALIA", "home_team": "Inter Milan"}
    assert _named(INTER, [cup], []) == ("Internazionale", "Liverpool")


def test_a_club_never_gets_the_name_of_a_dropped_source(monkeypatch):
    """Turkey comes from two sources, and only openfootball's rows are kept."""
    def league(source: str, home: str) -> pd.DataFrame:
        return pd.DataFrame([{
            "fixture_id": f"TUR.SUPERLIG|2026-2027|{home}|Galatasaray",
            "competition_id": "TUR.SUPERLIG", "source": source, "date_confirmed": True,
            "home_team": home, "away_team": "Galatasaray", "date": pd.Timestamp.now().normalize(),
        }])

    cup = pd.DataFrame([{**_tie("Fenerbahce", "Villarreal", "7"), "date_confirmed": True,
                         "date": pd.Timestamp.now().normalize()}])
    monkeypatch.setattr(bf.of, "build_all_schedules",
                        lambda *_, **__: league("openfootball", "Fenerbahçe"))
    monkeypatch.setattr(bf.odds_api, "build_all_schedules",
                        lambda **_: league("odds_api", "Fenerbahce"))
    monkeypatch.setattr(bf, "_espn_cups", lambda *_: cup)

    out = bf.build([2026], horizon_days=30)
    assert len(out) == 2
    assert set(out["home_team"]) == {"Fenerbahçe"}
