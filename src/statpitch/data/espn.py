"""Cup matches and results from ESPN's scoreboard (decision 006).

The leagues' results come from football-data.co.uk. For them ESPN only says which
matches are over, so that the health check can tell when a result is missing.

It is free and needs no key, but it is undocumented, so nothing in a reply is
trusted. A match that can't be read completely is left out and named in
`Reading.left_out`; a reply that isn't a scoreboard at all raises `EspnError`,
and the caller keeps what it had.

**Scores are 90 minutes.** ESPN's own score includes extra time, while our
predictions and every bet are about 90 minutes. A match that went further is
rebuilt from its goals, and refused unless they add up (`_after_90`).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from statpitch import paths, taxonomy
from statpitch.data import openfootball, store
from statpitch.data.http import PoliteSession
from statpitch.data.identity import EXTRA_ALIASES, ClubIndex

log = logging.getLogger(__name__)

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"

#: competition_id -> ESPN's league.
LEAGUES: dict[str, str] = {
    "UEFA.UCL": "uefa.champions",
    "UEFA.UEL": "uefa.europa",
    "UEFA.UECL": "uefa.europa.conf",
    "GER.DFB_POKAL": "ger.dfb_pokal",
}

#: The leagues. Read by `finished` only; their matches and results come from elsewhere.
RESULTS_CHECK: dict[str, str] = {
    "ENG.PL": "eng.1",
    "ESP.LALIGA": "esp.1",
    "GER.BUNDESLIGA": "ger.1",
    "ITA.SERIEA": "ita.1",
    "FRA.LIGUE1": "fra.1",
    "POR.PRIMEIRA": "por.1",
    "NED.EREDIVISIE": "ned.1",
    "TUR.SUPERLIG": "tur.1",
}

#: ESPN's round -> ours. A round that isn't here would silently get the wrong
#: format, so its matches are left out.
STAGES: dict[str, str] = {
    "league-phase": "league_phase",
    "knockout-round-playoffs": "knockout_playoff",
    "first-round": "round_1",
    "second-round": "round_2",
    "round-of-16": "round_of_16",
    "quarterfinals": "quarter_final",
    "semifinals": "semi_final",
    "final": "final",
}

SCHEDULED = "STATUS_SCHEDULED"
FULL_TIME = "STATUS_FULL_TIME"
EXTRA_TIME = "STATUS_FINAL_AET"
PENALTIES = "STATUS_FINAL_PEN"
FINISHED = (FULL_TIME, EXTRA_TIME, PENALTIES)
#: Called off. Left out like any unusable match, but nothing is wrong with it.
OFF = ("STATUS_POSTPONED", "STATUS_CANCELED")

_GOAL_COLUMNS = (
    "home_goals", "away_goals", "home_goals_aet", "away_goals_aet",
    "home_pens", "away_pens", "leg_number",
)

#: The most matches ESPN sends at once. A reply this long may be cut off.
LIMIT = 500

#: ESPN refuses the project's usual name (403), because it contains the word
#: "scraper". This one still says who is asking.
USER_AGENT = "StatPitch/2.0 (football analytics)"

_MINUTE = re.compile(r"^(\d{1,3})'")


class EspnError(RuntimeError):
    """The reply can't be used at all."""


def new_session() -> PoliteSession:
    return PoliteSession(headers={"User-Agent": USER_AGENT})


class _Unusable(ValueError):
    """One match can't be used. The message says why."""


@dataclass
class Reading:
    """What ESPN says about one competition."""

    #: Matches to come, shaped like every other fixture source.
    scheduled: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Finished matches, shaped like the cup results.
    played: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Matches not used, each with the reason.
    left_out: list[str] = field(default_factory=list)
    #: ESPN's id of every match in the reply, used or not.
    seen: set[str] = field(default_factory=set)


class Clubs:
    """Our name for a club, or a refusal. Never a guess."""

    def __init__(self) -> None:
        self.index = ClubIndex.load()
        roster = pd.read_parquet(paths.processed_dir() / "clubelo_roster_full.parquet")
        self.known = set(roster["clubelo_name"]) | set(EXTRA_ALIASES.values())
        for table in ("matches", "cups"):
            played = store.load(table)
            if not played.empty:
                names = set(played["home_team"]) | set(played["away_team"])
                self.known |= {self.index.canonical(name) for name in names}

    def check(self, name: str) -> None:
        if self.index.canonical(name) not in self.known:
            raise _Unusable(f"unknown club {name!r}")


def months(first: date, last: date) -> list[str]:
    """Every month from first to last. ESPN no longer accepts a range of days."""
    return [str(m).replace("-", "") for m in pd.period_range(first, last, freq="M")]


def fetch_month(competition_id: str, month: str, session: PoliteSession) -> list[dict]:
    """The matches of one month (`YYYYMM`)."""
    return _fetch(competition_id, LEAGUES[competition_id], month, session)


def finished(competition_id: str, season: int, session: PoliteSession) -> list[pd.Timestamp]:
    """The kickoff of every finished match of a league season, in UTC.

    Only the count matters, so no club name is read. Play-offs for a European
    place are left out: they aren't league matches, and our results lack them.
    """
    kickoffs = {}
    for year in (season, season + 1):
        for event in _fetch(competition_id, RESULTS_CHECK[competition_id], str(year), session):
            try:
                if (
                    int(event["season"]["year"]) == season
                    and "playoff" not in event["season"]["slug"]
                    and event["status"]["type"]["name"] in FINISHED
                ):
                    kickoffs[str(event["id"])] = pd.Timestamp(event["date"]).tz_convert("UTC")
            except (KeyError, TypeError, ValueError) as exc:
                raise EspnError(
                    f"{competition_id} {year}: a match not in the expected shape ({exc!r})"
                ) from exc
    return sorted(kickoffs.values())


def _fetch(competition_id: str, league: str, dates: str, session: PoliteSession) -> list[dict]:
    """The matches of one month (`YYYYMM`) or one year (`YYYY`)."""
    # Never cached: a stale copy would pass for a fresh answer.
    body = session.get_bytes(
        f"{BASE_URL}/{league}/scoreboard?dates={dates}&limit={LIMIT}", cache=False
    )
    try:
        reply = json.loads(body)
        events = reply["events"]
        leagues = [entry["slug"] for entry in reply["leagues"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise EspnError(f"{competition_id} {dates}: not a scoreboard ({exc!r})") from exc
    if leagues != [league] or not isinstance(events, list):
        raise EspnError(f"{competition_id} {dates}: a scoreboard of {leagues}, not {league}")
    if len(events) >= LIMIT:
        raise EspnError(f"{competition_id} {dates}: {len(events)} matches, so it may be cut off")
    return events


def read(
    competition_id: str,
    first: date,
    last: date,
    *,
    session: PoliteSession | None = None,
    clubs: Clubs | None = None,
) -> Reading:
    """Every match of a competition in the months from `first` to `last`.

    One bad month fails the whole reading: half a list looks like a complete one.
    """
    session = session or new_session()
    clubs = clubs or Clubs()
    reading = Reading()
    scheduled, played = [], []
    for month in months(first, last):
        for event in fetch_month(competition_id, month, session):
            label = f"{competition_id}: a match without a name"
            try:
                reading.seen.add(str(event["id"]))
                label = f"{competition_id}: {event['name']} ({event['date']})"
                match = _match(event, competition_id, clubs)
                status = event["status"]["type"]["name"]
                if status == SCHEDULED:
                    scheduled.append(_fixture(match, event))
                elif status in FINISHED:
                    played.append(_result(match, event, status))
                elif event["status"]["type"]["state"] != "in":
                    raise _Unusable(f"status {status}")
            except _Unusable as exc:
                reading.left_out.append(f"{label}: {exc}")
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
                reading.left_out.append(f"{label}: not in the expected shape ({exc!r})")
    reading.scheduled = _frame(scheduled, "fixture_id")
    reading.played = _frame(played, "match_id")
    if played:
        reading.played = reading.played.astype(dict.fromkeys(_GOAL_COLUMNS, "Int64"))
    return reading


def _frame(rows: list[dict], key: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows).sort_values("kickoff_utc")
        .drop_duplicates(subset=key, keep="last").reset_index(drop=True)
    )


def _sides(event: dict) -> dict[str, dict]:
    (competition,) = event["competitions"]
    sides = {side["homeAway"]: side for side in competition["competitors"]}
    if len(competition["competitors"]) != 2 or set(sides) != {"home", "away"}:
        raise _Unusable("not one home and one away club")
    return sides


def _match(event: dict, competition_id: str, clubs: Clubs) -> dict:
    """What a match to come and a finished one have in common."""
    competition = taxonomy.get(competition_id)
    sides = _sides(event)
    names = {side: str(sides[side]["team"]["displayName"]).strip() for side in sides}
    for name in names.values():
        clubs.check(name)
    if clubs.index.canonical(names["home"]) == clubs.index.canonical(names["away"]):
        raise _Unusable("the same club on both sides")

    slug = event["season"]["slug"]
    if slug not in STAGES:
        raise _Unusable(f"unknown round {slug!r}")
    stage = STAGES[slug]

    kickoff = pd.Timestamp(event["date"])
    if pd.isna(kickoff) or kickoff.tzinfo is None:
        raise _Unusable(f"no usable kickoff: {event['date']!r}")
    kickoff = kickoff.tz_convert("UTC")
    start_year = int(event["season"]["year"])
    if start_year != (kickoff.year if kickoff.month >= 7 else kickoff.year - 1):
        raise _Unusable(f"season {start_year} doesn't fit the date")
    season = f"{start_year}-{start_year + 1}"
    return {
        "competition_id": competition_id,
        "season": season,
        "stage": stage,
        "stage_detail": slug,
        "format": competition.resolve_format(stage=stage, season=season),
        "neutral_venue": competition.is_neutral_venue(stage),
        # Built from ESPN's names, not from the ones we show, which follow the
        # league's fixture list. An id must never change once it is published,
        # and the result finds its prediction by it.
        "fixture_id": openfootball.fixture_id(
            competition_id, season, names["home"], names["away"], stage, knockout=True,
        ),
        "date": kickoff.tz_localize(None).normalize(),
        "kickoff_utc": kickoff.isoformat(timespec="seconds"),
        "home_team": names["home"],
        "away_team": names["away"],
        "home_country": None,
        "away_country": None,
        "source": "espn",
        "odds_coverage": competition.odds_coverage,
    }


def _fixture(match: dict, event: dict) -> dict:
    # False while the day is known and the hour isn't: ESPN then sends midnight.
    timed = bool(event["competitions"][0]["timeValid"])
    return {
        **match,
        "kickoff": match["kickoff_utc"][11:16] if timed else None,
        "kickoff_utc": match["kickoff_utc"] if timed else None,
        "date_confirmed": timed,
        "api_event_id": str(event["id"]),
    }


def _result(match: dict, event: dict, status: str) -> dict:
    sides = _sides(event)
    final = {side: _goals(sides[side]["score"]) for side in sides}
    # Full time is 90 minutes, and it is published before the list of goals is
    # complete, so that list is only needed when the match went on.
    after_90 = final if status == FULL_TIME else _after_90(event, sides, final)
    further = status != FULL_TIME
    shootout = {
        side: _goals(sides[side]["shootoutScore"]) if status == PENALTIES else pd.NA
        for side in sides
    }
    leg = event["competitions"][0].get("leg")
    return {
        **match,
        "match_id": "|".join((
            match["competition_id"], f"{match['date']:%Y-%m-%d}", match["stage"],
            match["home_team"].replace(" ", ""), match["away_team"].replace(" ", ""),
        )),
        "season_start_year": int(match["season"][:4]),
        "home_goals": after_90["home"],
        "away_goals": after_90["away"],
        "home_goals_aet": final["home"] if further else pd.NA,
        "away_goals_aet": final["away"] if further else pd.NA,
        "home_pens": shootout["home"],
        "away_pens": shootout["away"],
        "went_to_extra_time": further,
        "went_to_penalties": status == PENALTIES,
        "leg_number": int(leg["value"]) if leg else pd.NA,
    }


def _goals(raw: object) -> int:
    """A whole number. ESPN sends the score as text and the shootout as a number."""
    if not re.fullmatch(r"\d{1,2}", str(raw)):
        raise _Unusable(f"score {raw!r}")
    return int(str(raw))


def _after_90(event: dict, sides: dict[str, dict], final: dict[str, int]) -> dict[str, int]:
    """The score after 90 minutes, added time included, from the list of goals.

    Two checks, because a missing goal would otherwise settle bets wrongly: all
    goals must add up to the final score, and the tie must have been level after
    90 minutes, or there would have been no extra time.
    """
    side_of = {side["team"]["id"]: name for name, side in sides.items()}
    total = {"home": 0, "away": 0}
    after_90 = {"home": 0, "away": 0}
    for detail in event["competitions"][0]["details"]:
        if not detail["scoringPlay"] or detail["shootout"]:
            continue
        # Added time reads "90'+3'", and the first minute of extra time "91'".
        minute = _MINUTE.match(detail["clock"]["displayValue"])
        if minute is None:
            raise _Unusable("a goal without a minute")
        side = side_of[detail["team"]["id"]]
        total[side] += 1
        after_90[side] += int(minute[1]) <= 90
    if total != final:
        raise _Unusable(f"its goals add up to {total}, not to {final}")

    # A second leg is level on aggregate, any other match on the night.
    tie = {
        name: int(sides[name]["score"] if sides[name].get("aggregateScore") is None
                  else sides[name]["aggregateScore"])
        for name in sides
    }
    lead = {name: tie[name] - (final[name] - after_90[name]) for name in tie}
    if lead["home"] != lead["away"]:
        raise _Unusable(f"extra time, but not level after 90 minutes: {after_90}")
    return after_90
