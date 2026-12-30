"""Fetching the current season (`data.refresh`), with every source faked."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from statpitch import taxonomy
from statpitch.data import espn, football_data, openfootball, refresh, store
from statpitch.data.http import FetchError
from statpitch.ops import jobs


def _matches(n: int, season: int = 2026) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [f"{season}-m{i}" for i in range(n)],
            "competition_id": "ENG.PL",
            "season": f"{season}-{season + 1}",
            "date": pd.date_range(f"{season}-08-15", periods=n),
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_goals": 1,
            "away_goals": 0,
        }
    )


@pytest.fixture
def sources(tmp_path, monkeypatch):
    taxonomy.registry()  # read once, before the data folder below hides its file
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    state = {"matches": _matches(3)}

    def down(*_args, **_kwargs):
        raise ConnectionError("source is down")

    monkeypatch.setattr(football_data, "download_all", lambda **_: [])
    monkeypatch.setattr(football_data, "build", lambda _: (state["matches"], pd.DataFrame()))
    monkeypatch.setattr(openfootball, "build_all", down)
    monkeypatch.setattr(espn, "Clubs", down)
    return state


def test_league_results_land_even_when_the_optional_sources_are_down(sources):
    report = refresh.refresh(2026)
    assert report.added == {"matches": 3}
    assert report.latest_result == "2026-08-17"
    assert len(report.problems) == 2
    assert len(store.load("matches")) == 3


def test_a_second_run_adds_only_what_is_new(sources):
    refresh.refresh(2026)
    sources["matches"] = _matches(5)
    assert refresh.refresh(2026).added["matches"] == 2


def test_no_league_results_is_an_error_not_an_empty_success(sources):
    sources["matches"] = _matches(0)
    with pytest.raises(football_data.IngestError):
        refresh.refresh(2026)


def test_a_truncated_download_cannot_delete_results(sources):
    refresh.refresh(2026)
    sources["matches"] = _matches(1)
    with pytest.raises(store.ShrinkageError):
        refresh.refresh(2026)
    assert len(store.load("matches")) == 3


@pytest.mark.parametrize(
    ("today", "season"), [("2026-12-24", 2026), ("2027-05-01", 2026), ("2027-07-01", 2027)]
)
def test_the_season_turns_over_in_july(today, season):
    assert refresh.current_season(pd.Timestamp(today)) == season


# --- a new season --------------------------------------------------------------

def test_the_first_results_of_a_season_delete_nothing_of_the_last(sources, monkeypatch):
    """Until December 2026 they replaced all of it, and the job stayed green."""
    monkeypatch.setattr(espn, "Clubs", lambda: None)
    monkeypatch.setattr(openfootball, "build_all", lambda _: pd.DataFrame())
    for season, n in ((2026, 5), (2027, 2)):
        played = _matches(n, season)
        ids = played[["match_id"]]
        cup = _results("UEFA.UCL", n, season=season)
        file = football_data.SeasonFile("ENG.PL", "E0", season, Path("E0.csv"))
        monkeypatch.setattr(football_data, "download_all", lambda f=file, **_: [f])
        monkeypatch.setattr(
            football_data, "build", lambda _, m=played, o=ids: (m, o.assign(snapshot="close"))
        )
        monkeypatch.setattr(
            football_data, "expected_goals", lambda *_, x=ids: x.assign(home_xg=1.0, away_xg=0.5)
        )
        monkeypatch.setattr(
            espn, "read", lambda competition_id, *_, c=cup, **__: espn.Reading(
                played=c if competition_id == "UEFA.UCL" else pd.DataFrame()
            )
        )
        refresh.refresh(season)
    for table in ("matches", "closing_odds", "match_xg", "cups"):
        held = store.load(table)["match_id"].str.extract(r"(20\d\d)")[0]
        assert held.value_counts().to_dict() == {"2026": 5, "2027": 2}, table


def test_a_season_without_files_yet_is_no_failure_and_the_cups_go_on(sources, monkeypatch):
    refresh.refresh(2026)
    sources["matches"] = pd.DataFrame()
    monkeypatch.setattr(refresh, "current_season", lambda: 2027)
    monkeypatch.setattr(espn, "Clubs", lambda: None)
    monkeypatch.setattr(espn, "read", lambda *_, **__: espn.Reading())
    monkeypatch.setattr(
        openfootball, "build_all", lambda _: _results("ENG.FA_CUP", 2, season=2027)
    )
    result = jobs.refresh_results()
    assert result.ok
    assert result.counts == {"cups": 2}
    assert "no league has 2027/2028 results yet" in result.warnings
    assert result.reason == "results now run through 2026-08-17"
    assert len(store.load("matches")) == 3


def test_files_that_disappear_during_a_season_are_a_failure(sources):
    refresh.refresh(2026)
    sources["matches"] = pd.DataFrame()
    with pytest.raises(football_data.IngestError):
        refresh.refresh(2026)


def test_files_that_cannot_be_read_are_a_failure_in_july_too(sources, monkeypatch):
    refresh.refresh(2026)
    sources["matches"] = pd.DataFrame()
    monkeypatch.setattr(football_data, "download_all", lambda **_: ["an error page"])
    with pytest.raises(football_data.IngestError):
        refresh.refresh(2027)


# --- xG -----------------------------------------------------------------------

@pytest.fixture
def league_files(sources, tmp_path, monkeypatch):
    """Refreshes from league files with these columns after the score."""
    def go(columns: str, *rows: str, competition_id="ENG.PL"):
        path = tmp_path / "league.csv"
        path.write_text("\n".join([f"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG{columns}", *rows]))
        files = [football_data.SeasonFile(competition_id, "E0", 2026, path)]
        matches = football_data.parse_matches(files[0])
        monkeypatch.setattr(football_data, "download_all", lambda **_: files)
        monkeypatch.setattr(football_data, "build", lambda _: (matches, pd.DataFrame()))
        return refresh.refresh(2026), store.load("match_xg")

    return go


def test_xg_comes_with_the_results_and_belongs_to_the_right_match(league_files):
    report, xg = league_files(
        ",HxG,AxG",
        "E0,21/08/2026,Arsenal,Coventry,3,0,1.88,0.2",
        "E0,22/08/2026,Leeds,Everton,,,0.5,0.6",  # not played
        "SC1,22/08/2026,Ayr,Raith,1,0,0.7,0.8",  # another league's row
        "E0,23/08/2026,Fulham,Chelsea,1,2,,",  # no xG yet
        "E0,24/08/2026,Hull,Burnley,1,1,1.1,1.3",
    )
    assert report.added["match_xg"] == 2
    assert xg.set_index("match_id").T.to_dict("list") == {
        "ENG.PL|2026-08-21|Arsenal|Coventry": [1.88, 0.2],
        "ENG.PL|2026-08-24|Hull|Burnley": [1.1, 1.3],
    }


def test_files_without_xg_are_reported_and_what_we_hold_stays(league_files):
    row = "E0,21/08/2026,Arsenal,Coventry,3,0"
    league_files(",HxG,AxG", f"{row},1.88,0.2")
    report, xg = league_files("", row)
    assert "match_xg not refreshed: the league files have no xG" in report.problems
    assert len(xg) == 1


def test_a_league_the_model_never_had_xg_for_gets_none(league_files):
    _, xg = league_files(
        ",HxG,AxG", "E0,21/08/2026,Ajax,PSV,3,0,1.88,0.2", competition_id="NED.EREDIVISIE"
    )
    assert xg.empty


# --- the cups -----------------------------------------------------------------

def _results(
    competition_id: str, n: int, source: str = "espn", season: int = 2026
) -> pd.DataFrame:
    return pd.DataFrame({
        "match_id": [f"{competition_id}|{season}|{i}" for i in range(n)],
        "competition_id": competition_id, "season": f"{season}-{season + 1}",
        "season_start_year": season,
        "home_goals": 1, "away_goals": 0, "source": source,
    })


@pytest.fixture
def cups(sources, monkeypatch):
    """Refreshes with these results per cup, or an error. Missing means none."""
    monkeypatch.setattr(espn, "Clubs", lambda: None)

    def go(openfootball_rows=None, left_out=(), **answers):
        monkeypatch.setattr(
            openfootball, "build_all",
            lambda _: pd.DataFrame() if openfootball_rows is None else openfootball_rows,
        )

        def read(competition_id, first, last, *, session, clubs):
            answer = answers.get(competition_id.replace(".", "_"), 0)
            if isinstance(answer, Exception):
                raise answer
            played = _results(competition_id, answer) if answer else pd.DataFrame()
            return espn.Reading(played=played, left_out=list(left_out))

        monkeypatch.setattr(espn, "read", read)
        report = refresh.refresh(2026)
        held = store.load("cups")
        counts = {} if held.empty else held["competition_id"].value_counts().to_dict()
        return counts, " / ".join(report.problems)

    return go


def test_cup_results_are_stored_and_openfootball_is_not_needed(cups):
    counts, problems = cups(UEFA_UCL=3, GER_DFB_POKAL=2)
    assert counts == {"UEFA.UCL": 3, "GER.DFB_POKAL": 2}
    assert "openfootball has no files" in problems


def test_both_sources_are_kept_and_espn_wins_for_its_cups(cups):
    rows = pd.concat([_results("ENG.FA_CUP", 4, "openfootball"),
                      _results("UEFA.UCL", 1, "openfootball")])
    assert cups(rows, UEFA_UCL=3)[0] == {"ENG.FA_CUP": 4, "UEFA.UCL": 3}


@pytest.mark.parametrize("bad", [FetchError("down"), espn.EspnError("not a scoreboard"), 2, 0])
def test_a_failed_or_short_cup_keeps_its_results_and_the_others_still_grow(cups, bad):
    cups(UEFA_UCL=3, UEFA_UEL=1)
    counts, problems = cups(UEFA_UCL=bad, UEFA_UEL=5)
    assert counts == {"UEFA.UCL": 3, "UEFA.UEL": 5}
    assert "UEFA.UCL has" in problems and "keeping ours" in problems


def test_a_result_that_was_left_out_is_reported(cups):
    assert "unknown club" in cups(left_out=["UEFA.UCL: unknown club"], UEFA_UCL=1)[1]


def test_no_cup_results_at_all_is_reported(cups):
    counts, problems = cups()
    assert counts == {} and "cups not refreshed" in problems
