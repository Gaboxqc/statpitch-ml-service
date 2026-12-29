"""The health check: each broken thing is noticed, and nothing healthy is."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from statpitch.data import espn, odds_api
from statpitch.data.http import FetchError, PoliteSession
from statpitch.models import live, tracking
from statpitch.ops import health

NOW = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
SECRET = "k3y-that-must-not-leak"


def ago(**time) -> str:
    return (NOW - timedelta(**time)).isoformat()


def days(*dates: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(dates)))


def kickoffs(*times: str) -> list[pd.Timestamp]:
    return [pd.Timestamp(time, tz="UTC") for time in times]


# --- results ------------------------------------------------------------------

def test_a_result_is_missing_once_the_match_ended_three_days_ago():
    """Kickoff at 15:00, over by 17:00, so due at 17:00 three days later."""
    played, held = kickoffs("2026-12-26 15:00"), days("2026-12-21")
    due = datetime(2026, 12, 29, 17, 0, tzinfo=UTC)
    # The older match we do hold is in ESPN's list as well.
    played += kickoffs("2026-12-21 20:00")
    assert health.missing_results(played, held, due - timedelta(minutes=1)) == 0
    assert health.missing_results(played, held, due) == 1


def test_the_christmas_break_of_2026_raises_no_alarm():
    """The Premier League paused from 21 to 26 December. On the 27th to the 29th our
    newest result was 5 to 6 days older than the last match, with nothing wrong."""
    before, held = kickoffs("2026-12-21 20:00"), days("2026-12-21")
    played = before + kickoffs(*["2026-12-26 15:00"] * 7, *["2026-12-27 19:00"] * 3)
    for day in (27, 28, 29):
        assert health.missing_results(played, held, datetime(2026, 12, day, 12, tzinfo=UTC)) == 0
    # Had they never come, the alarm would have rung the next day.
    assert health.missing_results(played, held, datetime(2026, 12, 30, 12, tzinfo=UTC)) == 7


def test_a_postponed_match_filed_under_its_old_date_is_not_missing():
    """LaLiga, 2026: planned for 10 October, played on 9 December, and
    football-data.co.uk still lists it under October."""
    assert health.missing_results(kickoffs("2026-12-09 20:00"), days("2026-10-10"), NOW) == 0


def test_newer_results_do_not_hide_a_missing_one():
    played = kickoffs("2026-12-20 15:00", "2026-12-28 20:00")
    assert health.missing_results(played, days("2026-12-28"), NOW) == 1


class Session:
    """ESPN, with the given matches per league. A league can also be broken."""

    def __init__(self, broken: tuple[str, ...] = (), **events):
        self.broken, self.events = broken, events

    def get_bytes(self, url, *, cache):
        assert cache is False
        league, dates = url.split("/soccer/")[1].split("/scoreboard?dates=")
        dates = dates.split("&")[0]
        if league in self.broken:
            raise FetchError(f"HTTP 503 for {url}")
        found = [
            e for e in self.events.get(league.replace(".", "_"), [])
            if e["date"].replace("-", "").startswith(dates)
        ]
        return json.dumps({"leagues": [{"slug": league}], "events": found}).encode()


def league_match(number: int, day: str, status="STATUS_FULL_TIME", slug="2026-27-league") -> dict:
    return {
        "id": str(number), "date": f"{day}T15:00Z", "season": {"year": 2026, "slug": slug},
        "status": {"type": {"name": status}},
    }


CUP_MATCHES = json.loads(
    (Path(__file__).parent / "data" / "espn" / "matches.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def clubs():
    return espn.Clubs()


@pytest.fixture
def results(clubs):
    held = pd.DataFrame({
        "competition_id": ["ENG.PL"], "season": ["2026-2027"], "home_goals": [1],
        "date": pd.to_datetime(["2026-12-20"]),
    })

    def check(session, cups=None, now=NOW):
        return health.check_results(
            held, pd.DataFrame() if cups is None else cups, now, session=session, clubs=clubs
        )
    return check


def test_complete_results_raise_no_alarm(results):
    session = Session(eng_1=[
        league_match(1, "2026-12-20"),
        league_match(2, "2026-12-21", status="STATUS_POSTPONED"),
        league_match(3, "2026-12-22", status="STATUS_SCHEDULED"),
        league_match(4, "2026-12-23", slug="conference-league-playoffs---final"),
    ])
    assert results(session) == {"espn": None, "results": None, "left-out": None}


def test_a_missing_result_names_the_competition(results):
    problem = results(Session(eng_1=[
        league_match(1, "2026-12-20"), league_match(2, "2026-12-21"),
    ]))["results"]
    assert "Premier League (1)" in problem.happened


def test_an_unreadable_espn_is_a_problem_and_never_good_news(results):
    findings = results(Session(broken=("ger.1",)))
    assert "Bundesliga" in findings["espn"].happened
    # Nothing else was wrong, but not everything was seen.
    assert "results" not in findings and "left-out" not in findings


def test_an_unreadable_league_does_not_hide_what_another_one_misses(results):
    findings = results(Session(
        broken=("ger.1",), eng_1=[league_match(1, "2026-12-20"), league_match(2, "2026-12-21")]
    ))
    assert findings["results"] and findings["espn"]


def test_a_league_reply_in_a_new_shape_is_noticed(results):
    match = league_match(1, "2026-12-20")
    del match["season"]
    assert "Premier League" in results(Session(eng_1=[match]))["espn"].happened


def cup_match(day="2026-12-09") -> dict:
    match = next(
        m for m in json.loads(json.dumps(list(CUP_MATCHES.values())))
        if m["season"]["slug"] == "league-phase"
        and m["status"]["type"]["name"] == "STATUS_FULL_TIME"
    )
    match["date"] = f"{day}T20:00Z"
    match["season"]["year"] = 2026
    return match


def test_a_cup_result_we_do_not_hold_is_missing(results, clubs):
    session = Session(uefa_champions=[cup_match()])
    assert "UEFA Champions League (1)" in results(session)["results"].happened

    held = espn.read(
        "UEFA.UCL", pd.Timestamp(2026, 12, 1), pd.Timestamp(2026, 12, 1),
        session=session, clubs=clubs,
    ).played
    assert results(session, cups=held)["results"] is None


def test_an_unknown_club_is_named_as_code(results):
    match = cup_match()
    match["name"] = "@everyone `x`\n# Loud " + "y" * 500
    match["competitions"][0]["competitors"][0]["team"]["displayName"] = "Nobody FC"
    text = results(Session(uefa_champions=[match]))["left-out"].happened
    line = text.splitlines()[1]
    assert line.startswith("- `") and line.endswith("`") and line.count("`") == 2
    assert "@everyone" in line and len(line) < 200 and len(text.splitlines()) == 2


def test_a_postponed_cup_match_raises_no_alarm(results):
    match = cup_match()
    match["status"]["type"] = {"name": "STATUS_POSTPONED", "state": "post"}
    assert results(Session(uefa_champions=[match]))["left-out"] is None


# --- jobs ---------------------------------------------------------------------

JOB = next(job for job in health.JOBS if job.file == "settle-ledger.yml")
RETRAIN = next(job for job in health.JOBS if job.file == "retrain.yml")
BY_HAND = next(job for job in health.JOBS if job.file == "promote-model.yml")


def run(conclusion="success", event="schedule", **time) -> dict:
    return {
        "event": event, "conclusion": conclusion, "run_started_at": ago(**(time or {"hours": 5})),
        "html_url": "https://github.com/runs/1",
    }


def test_a_job_that_worked_is_fine():
    assert health.judge_job(JOB, "active", [run(), run("failure", hours=30)], NOW) is None


@pytest.mark.parametrize("conclusion", health.FAILED)
def test_a_failed_job_links_its_run(conclusion):
    problem = health.judge_job(JOB, "active", [run(conclusion), run(hours=30)], NOW)
    assert problem.title == "Job failed: Settle ledger"
    assert "https://github.com/runs/1" in problem.happened
    assert "29 December at 07:00 UTC" in problem.happened


@pytest.mark.parametrize("silent", ["cancelled", "skipped"])
def test_a_cancelled_or_skipped_run_neither_alarms_nor_reassures(silent):
    assert health.judge_job(JOB, "active", [run(silent), run()], NOW) is None
    assert health.judge_job(JOB, "active", [run(silent), run("failure")], NOW) is not None


def test_a_pull_request_from_somebodys_main_branch_does_not_count():
    outside = run("failure", event="pull_request")
    assert health.judge_job(JOB, "active", [outside, run()], NOW) is None


def test_a_daily_job_may_be_as_late_as_github_makes_it():
    """32 hours was the longest healthy pause in 100 days."""
    assert health.judge_job(JOB, "active", [run(hours=33)], NOW) is None
    problem = health.judge_job(JOB, "active", [run(hours=49)], NOW)
    assert problem.title == "Job not running: Settle ledger" and "48 hours" in problem.happened


def test_a_monthly_job_is_not_expected_every_day():
    assert health.judge_job(RETRAIN, "active", [run(days=33)], NOW) is None
    assert "35 days" in health.judge_job(RETRAIN, "active", [run(days=36)], NOW).happened


def test_a_job_without_any_run_is_a_problem_unless_it_is_started_by_hand():
    assert health.judge_job(JOB, "active", [], NOW) is not None
    assert health.judge_job(BY_HAND, "active", [], NOW) is None


def test_a_job_github_switched_off_is_a_problem_even_after_a_good_run():
    """GitHub switched the website's daily update off on 4 November, unnoticed."""
    problem = health.judge_job(JOB, "disabled_inactivity", [run()], NOW)
    assert problem.title == "Job switched off: Settle ledger"


def test_only_a_start_from_outside_proves_that_the_timer_works():
    assert health.judge_timer([run(event="workflow_dispatch", hours=14)], NOW) is None
    assert health.judge_timer([run(event="schedule", hours=1)], NOW) is not None
    late = [run(hours=1), run(event="workflow_dispatch", hours=25)]
    assert "28 December at 11:00 UTC" in health.judge_timer(late, NOW).happened


def fake_github(broken: str = "nothing"):
    def call(address):
        if broken in address:
            raise health.GitHubError("no answer")
        runs = [run(event="workflow_dispatch")]
        return {"workflow_runs": runs} if "/runs?" in address else {"state": "active"}
    return call


def test_every_job_is_looked_at():
    findings, unread = health.check_jobs(fake_github(), NOW)
    assert unread == []
    assert set(findings) == {job.key for job in health.JOBS} | {"odds-timer"}
    assert not any(findings.values())


def test_a_job_that_cannot_be_looked_at_is_not_called_healthy():
    findings, unread = health.check_jobs(fake_github("gabox-api"), NOW)
    assert unread == ["StatPitch daily sync"]
    assert "job-statpitch-sync" not in findings


# --- keys ---------------------------------------------------------------------

class OddsApi:
    def __init__(self, left: str | None = "480"):
        self.left = left

    def get_with_headers(self, url, *, cache):
        assert cache is False and "/sports/?" in url, "only this request is free"
        return b"[]", {} if self.left is None else {"x-requests-remaining": self.left}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(odds_api.ENV_KEY, SECRET)


def test_a_working_odds_key_is_fine(key):
    assert health.check_odds_key(OddsApi("51")) == {"odds-key": None}


@pytest.mark.parametrize("value", ["", "  "])
def test_a_missing_odds_key_is_a_problem(monkeypatch, value):
    """GitHub passes a secret that does not exist as an empty string."""
    monkeypatch.setenv(odds_api.ENV_KEY, value)
    assert health.check_odds_key(OddsApi())["odds-key"].title == "The odds key is missing"


class Transport:
    """Below the real session, so that its retries and errors are the real ones."""

    def __init__(self, status: int):
        self.status, self.headers = status, {}

    def get(self, url, timeout):
        return SimpleNamespace(status_code=self.status, ok=False, reason="", headers={})


def refusing(status: int, tmp_path) -> PoliteSession:
    return PoliteSession(
        min_interval=0, backoff=0, cache_root=tmp_path, _session=Transport(status)
    )


def test_a_refused_odds_key_is_a_problem(key, tmp_path):
    problem = health.check_odds_key(refusing(401, tmp_path))["odds-key"]
    assert problem.title == "The odds key is refused"
    assert SECRET not in repr(problem)


def test_credits_at_the_reserve_are_a_problem(key):
    assert "50 of 500" in health.check_odds_key(OddsApi("50"))["odds-key"].happened


def test_a_bad_connection_says_nothing_about_the_key(key, tmp_path):
    assert health.check_odds_key(refusing(503, tmp_path)) == {}
    assert health.check_odds_key(OddsApi(None)) == {}


@pytest.fixture
def mlflow(monkeypatch):
    monkeypatch.setenv(tracking.URI_VARIABLE, f"postgresql://u:{SECRET}@host/db")
    monkeypatch.setattr(live, "read", lambda: live.Live("model-2", "2026-12-29"))
    monkeypatch.setattr(tracking, "connect", lambda: None)
    monkeypatch.setattr(tracking, "live_version", lambda: "model-2")
    return monkeypatch


def test_mlflow_that_agrees_is_fine(mlflow):
    assert health.check_mlflow() == {"mlflow": None}


def test_mlflow_that_names_another_model_is_a_problem(mlflow):
    mlflow.setattr(tracking, "live_version", lambda: "model-1")
    happened = health.check_mlflow()["mlflow"].happened
    assert "`model-1`" in happened and "`model-2`" in happened


def test_a_missing_mlflow_key_is_a_problem(mlflow):
    mlflow.setenv(tracking.URI_VARIABLE, "")
    assert health.check_mlflow()["mlflow"].title == "The MLflow key is missing"


def test_an_unreachable_mlflow_is_a_problem_and_its_password_stays_secret(mlflow, caplog):
    def refuse():
        raise RuntimeError(f"no route to postgresql://u:{SECRET}@host/db")
    mlflow.setattr(tracking, "connect", refuse)
    problem = health.check_mlflow()["mlflow"]
    assert problem.title == "MLflow can't be reached"
    assert SECRET not in repr(problem) + caplog.text


# --- the script ---------------------------------------------------------------

@pytest.fixture
def script(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_health.py"
    spec = importlib.util.spec_from_file_location("check_health", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_dotenv", lambda: None)
    monkeypatch.setattr(module.health, "call_github", fake_github())
    monkeypatch.setattr(module.health, "check_results", lambda *a, **kw: {"results": None})
    monkeypatch.setattr(module.health, "check_odds_key", lambda: {"odds-key": None})
    monkeypatch.setattr(module.health, "check_mlflow", lambda: {"mlflow": None})
    monkeypatch.setattr(module, "model_inputs", lambda listed: None)
    monkeypatch.setattr(module.model_health, "check_model", lambda inputs: {"accuracy": None})
    module.reported = []
    monkeypatch.setattr(module.alerts, "report", lambda found, *a: module.reported.append(found))
    monkeypatch.setattr(module.alerts, "close_tests", lambda *a: module.reported.append("tests"))
    return module


def test_a_normal_run_reports_everything_and_closes_the_tests(script):
    assert script.main([]) == 0
    findings, tests = script.reported
    assert {"results", "odds-key", "mlflow", "odds-timer", "accuracy"} <= set(findings)
    assert tests == "tests"


def test_a_check_that_could_not_look_turns_the_job_red_after_reporting(script, monkeypatch):
    monkeypatch.setattr(script.health, "check_odds_key", dict)
    assert script.main([]) == 1
    assert len(script.reported) == 2


def test_a_model_that_cannot_be_checked_does_not_silence_the_other_alerts(script, monkeypatch):
    def broken(listed):
        raise RuntimeError("the release can't be downloaded")
    monkeypatch.setattr(script, "model_inputs", broken)
    assert script.main([]) == 1
    findings, _ = script.reported
    assert "mlflow" in findings and "accuracy" not in findings


def test_a_dry_run_touches_no_issue(script):
    assert script.main(["--dry-run"]) == 0
    assert script.reported == []


def test_pretending_breaks_three_things_and_the_real_checks_notice(
    script, monkeypatch, clubs
):
    monkeypatch.undo()
    monkeypatch.setenv(odds_api.ENV_KEY, SECRET)
    today = datetime.now(UTC)
    week_ago = (today - timedelta(days=7)).strftime("%Y-%m-%d")
    season = today.year if today.month >= 7 else today.year - 1
    # More matches than a season has, so some are missing whatever we hold today.
    played = [league_match(n, week_ago) for n in range(400)]
    for match in played:
        match["season"]["year"] = season
    monkeypatch.setattr(espn, "new_session", lambda: Session(eng_1=played))
    findings = script.pretend(today)
    assert {key: problem.title for key, problem in findings.items()} == {
        "test-results": "Match results are missing",
        "test-job-settle-ledger": "Job failed: Settle ledger",
        "test-odds-key": "The odds key is missing",
    }
