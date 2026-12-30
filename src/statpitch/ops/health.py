"""Is anything broken that nobody has been told about? (R5, decision 010)

Every check answers in one of three ways, and the third matters most:

* a `Problem`, which `ops.alerts` turns into a GitHub issue;
* None, meaning it looked and all is well, which closes the issue;
* nothing at all, meaning it could not look. The issue stays as it is, and the
  health check itself turns red, because silence must never pass for health.

The checks only read. The repositories are public and so are their issues, so a
`Problem` never holds a key, a log or an address with a key in it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd

from statpitch import taxonomy
from statpitch.data import espn, odds_api, refresh, scores
from statpitch.data.football_data_live import SOURCE_TZ
from statpitch.data.http import FetchError, PoliteSession
from statpitch.models import live, tracking

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Problem:
    title: str
    #: What was seen, what it leads to and what to do, as Markdown.
    happened: str
    means: str
    todo: str


#: The answers by the name of the check. A name left out could not be checked.
Findings = dict[str, Problem | None]

#: Reads one address of GitHub's API.
GitHub = Callable[[str], dict]

ML_REPO = "Gaboxqc/statpitch-ml-service"
API_REPO = "Gaboxqc/gabox-api"


def when(moment: datetime) -> str:
    utc = moment.astimezone(UTC)
    return f"{utc.day} {utc:%B} at {utc:%H:%M} UTC"


def quoted(text: str, limit: int = 160) -> str:
    """Text from outside, as code: it can't mention anyone, link or format."""
    flat = " ".join(text.replace("`", "'").split())
    return f"`{flat if len(flat) <= limit else flat[: limit - 1] + '…'}`"


# --- results ------------------------------------------------------------------

#: How long a result may take. football-data.co.uk is often one to three days late.
RESULT_DELAY = timedelta(days=3)

#: Kickoff to final whistle, generously: a match is not over while it is played.
MATCH_LENGTH = timedelta(hours=2)


def missing_results(finished: list[pd.Timestamp], held: pd.Series, now: datetime) -> int:
    """How many matches ended over `RESULT_DELAY` ago without a result here.

    `held` is the date of every result we have this season. Matches are counted,
    not paired: ESPN names clubs differently, and a postponed match sometimes
    keeps its old date in our source.

    It is not "our newest result is older than the last match", which is true
    after every break until the source catches up.
    """
    cutoff = pd.Timestamp(now - RESULT_DELAY - MATCH_LENGTH)
    due = sum(kickoff <= cutoff for kickoff in finished)
    # The source dates its matches in UK time.
    last_day = cutoff.tz_convert(SOURCE_TZ).tz_localize(None).normalize()
    return max(0, due - int((held <= last_day).sum()))


def check_results(
    matches: pd.DataFrame,
    cups: pd.DataFrame,
    now: datetime,
    *,
    session: PoliteSession | None = None,
    clubs: espn.Clubs | None = None,
) -> Findings:
    """Compare our results with the matches ESPN calls finished."""
    session = session or espn.new_session()
    clubs = clubs or espn.Clubs()
    today = pd.Timestamp(now).tz_convert(None)
    season = refresh.current_season(today)
    unread: list[str] = []
    missing: dict[str, int] = {}
    left_out: list[str] = []

    this_season = matches[
        (matches["season"] == f"{season}-{season + 1}") & matches["home_goals"].notna()
    ]
    for competition_id in espn.RESULTS_CHECK:
        try:
            finished = espn.finished(competition_id, season, session)
        except (FetchError, espn.EspnError) as exc:
            log.warning("%s", exc)
            unread.append(competition_id)
            continue
        held = this_season.loc[this_season["competition_id"] == competition_id, "date"]
        missing[competition_id] = missing_results(finished, held, now)

    results = scores.cup_results(cups)
    for competition_id in espn.LEAGUES:
        try:
            reading = espn.read(
                competition_id, today - pd.DateOffset(months=1), today + pd.DateOffset(months=1),
                session=session, clubs=clubs,
            )
        except (FetchError, espn.EspnError) as exc:
            log.warning("%s", exc)
            unread.append(competition_id)
            continue
        cutoff = now - RESULT_DELAY - MATCH_LENGTH
        missing[competition_id] = sum(
            str(match["fixture_id"]) not in results
            and datetime.fromisoformat(str(match["kickoff_utc"])) <= cutoff
            for match in reading.played.to_dict("records")
        )
        left_out += [
            reason for reason in reading.left_out
            if not reason.endswith(tuple(f": status {status}" for status in espn.OFF))
        ]

    findings: Findings = {"espn": _unread(unread) if unread else None}
    late = {_name(c): count for c, count in missing.items() if count}
    # Good news needs every competition. Bad news doesn't.
    if late or not unread:
        findings["results"] = _late(late) if late else None
    if left_out or not unread:
        findings["left-out"] = _left_out(left_out) if left_out else None
    return findings


def _name(competition_id: str) -> str:
    return taxonomy.get(competition_id).name


def _late(late: dict[str, int]) -> Problem:
    counts = ", ".join(f"{name} ({count})" for name, count in late.items())
    return Problem(
        title="Match results are missing",
        happened=f"ESPN says these matches ended over 3 days ago, and we have no result: {counts}.",
        means="Picks don't settle, predictions aren't scored, and the model works with old form.",
        todo=(
            "Open the last run of "
            f"[Refresh results]({_page(ML_REPO, 'refresh-results.yml')}) and look for warnings. "
            "If it is fine, the source is late: check football-data.co.uk for the leagues."
        ),
    )


def _unread(competitions: list[str]) -> Problem:
    return Problem(
        title="ESPN can't be read",
        happened="No usable answer for: " + ", ".join(map(_name, competitions)) + ".",
        means=(
            "Matches and results of the European cups and the German cup stop updating. "
            "Missing league results can't be noticed either."
        ),
        todo=(
            "Often it is back by the next check. If this issue is still open after two days, "
            "ESPN has probably changed its reply, and `data/espn.py` needs a fix."
        ),
    )


def _left_out(reasons: list[str]) -> Problem:
    shown = "\n".join(f"- {quoted(reason)}" for reason in reasons[:10])
    more = f"\n- and {len(reasons) - 10} more" if len(reasons) > 10 else ""
    return Problem(
        title="Cup matches are left out",
        happened=f"{len(reasons)} cup match(es) from ESPN could not be used:\n{shown}{more}",
        means="These matches are not on the site, or their result is missing.",
        todo="For an unknown club, add its name to `EXTRA_ALIASES` in `data/identity.py`.",
    )


# --- jobs ---------------------------------------------------------------------

DAILY = timedelta(hours=48)
WEEKLY = timedelta(days=9)
MONTHLY = timedelta(days=35)


@dataclass(frozen=True)
class Job:
    repo: str
    file: str
    name: str
    #: How long it may go without a successful run. None for one without a schedule.
    #: The longest healthy pause of a daily job was 32 hours (September to December
    #: 2026), because GitHub starts them late.
    every: timedelta | None
    means: str

    @property
    def key(self) -> str:
        return f"job-{self.file.removesuffix('.yml')}"


#: Every job but the health check. `test_deployment.py` fails when one is missing.
JOBS = (
    Job(ML_REPO, "refresh-results.yml", "Refresh results", DAILY,
        "New results and updated predictions don't arrive."),
    Job(ML_REPO, "settle-ledger.yml", "Settle ledger", DAILY,
        "Finished picks don't get their result."),
    Job(ML_REPO, "capture-odds.yml", "Capture odds", DAILY,
        "There are no new prices, so there are no new picks."),
    Job(ML_REPO, "flag-card.yml", "Flag card", DAILY,
        "The day's picks are not recorded, and that can't be done later."),
    Job(ML_REPO, "closing-odds.yml", "Closing odds", DAILY,
        "Prices near kickoff are not saved, and they can't be bought later."),
    Job(ML_REPO, "refresh-fixtures.yml", "Refresh fixtures", WEEKLY,
        "New matches and changed kickoff times don't arrive."),
    Job(ML_REPO, "retrain.yml", "Retrain", MONTHLY,
        "The current model stays live. Predictions keep working."),
    Job(ML_REPO, "fetch-club-elo.yml", "Fetch Club Elo", DAILY,
        "Club Elo ratings would not come back by themselves once their source recovers."),
    Job(ML_REPO, "write-explanations.yml", "Write explanations", DAILY,
        "Match pages show the fixed template instead of a text by the AI model."),
    Job(ML_REPO, "promote-model.yml", "Promote a model", None,
        "The model you chose may not be live, or MLflow may name another one."),
    Job(ML_REPO, "ci.yml", "CI", None,
        "The code or data on `main` fails its tests, so the site may show something wrong."),
    Job(API_REPO, "statpitch-sync.yml", "StatPitch daily sync", DAILY,
        "The website keeps yesterday's matches and results."),
)

FAILED = ("failure", "timed_out", "startup_failure")

#: The Cloudflare timer starts "Closing odds" every 30 minutes from 09:10 to 20:40
#: UTC, so its longest normal pause is 12.5 hours.
TIMER_SILENCE = timedelta(hours=24)
TIMER_JOB = "closing-odds.yml"


def _page(repo: str, file: str) -> str:
    return f"https://github.com/{repo}/actions/workflows/{file}"


def _started(run: dict) -> datetime:
    return datetime.fromisoformat(run["run_started_at"])


def judge_job(job: Job, state: str, runs: list[dict], now: datetime) -> Problem | None:
    """`runs` are the finished runs on `main`, newest first.

    Cancelled and skipped runs say nothing about the job, so they don't count.
    """
    decided = [
        run for run in runs
        # A pull request from someone's own `main` branch is listed here as well.
        if run["event"] != "pull_request" and run["conclusion"] in ("success", *FAILED)
    ]
    page = _page(job.repo, job.file)
    if state != "active":
        return Problem(
            title=f"Job switched off: {job.name}",
            happened=f"GitHub lists [this job]({page}) as {quoted(state)}.",
            means=job.means,
            todo="Open the job and press \"Enable workflow\".",
        )
    if decided and decided[0]["conclusion"] in FAILED:
        last = decided[0]
        run = f"[open the run]({last['html_url']})"
        # Not "Re-run": that starts from the old commit, and a job that writes
        # data could then no longer push it.
        again = (
            "and fix it before anything else is merged." if job.file == "ci.yml"
            else f"then press \"Run workflow\" on [the job's page]({page})."
        )
        return Problem(
            title=f"Job failed: {job.name}",
            happened=f"The last run failed on {when(_started(last))}: {run}.",
            means=job.means,
            todo=f"Open the run and read the red step, {again}",
        )
    good = [_started(run) for run in decided if run["conclusion"] == "success"]
    if job.every is not None and (not good or now - max(good) > job.every):
        last_good = (
            f"The last good run was on {when(max(good))}" if good else "No good run is listed"
        )
        return Problem(
            title=f"Job not running: {job.name}",
            happened=f"{last_good}. It should not go {_span(job.every)} without one.",
            means=job.means,
            todo=f"Open [the job]({page}) and press \"Run workflow\".",
        )
    return None


def _span(limit: timedelta) -> str:
    return "48 hours" if limit == DAILY else f"{limit.days} days"


def judge_timer(runs: list[dict], now: datetime) -> Problem | None:
    """Has the timer started "Closing odds"? GitHub's own schedule doesn't count."""
    starts = [_started(run) for run in runs if run["event"] == "workflow_dispatch"]
    if starts and now - max(starts) <= TIMER_SILENCE:
        return None
    last = (
        f"The last start that wasn't GitHub's own was on {when(max(starts))}"
        if starts else "It has never started the job"
    )
    guide = f"https://github.com/{ML_REPO}/blob/main/ops/odds-timer/README.md"
    return Problem(
        title="The odds timer is silent",
        happened=f"The Cloudflare timer has not started \"Closing odds\" for 24 hours. {last}.",
        means=(
            "Most matches get no price near kickoff, so their picks can't be compared with the "
            "closing price. These prices can't be bought later."
        ),
        todo=(
            f"Check the timer in Cloudflare with [this guide]({guide}). "
            "The usual cause is an expired GitHub token."
        ),
    )


def check_jobs(github: GitHub, now: datetime) -> tuple[Findings, list[str]]:
    """The findings, and the jobs that could not be looked at."""
    findings: Findings = {}
    unread = []
    for job in JOBS:
        address = f"repos/{job.repo}/actions/workflows/{job.file}"
        try:
            state = github(address)["state"]
            runs = github(f"{address}/runs?branch=main&status=completed&per_page=100")
            findings[job.key] = judge_job(job, state, runs["workflow_runs"], now)
            if job.file == TIMER_JOB:
                findings["odds-timer"] = judge_timer(runs["workflow_runs"], now)
        except (GitHubError, KeyError, TypeError, ValueError) as exc:
            log.error("could not check %s: %r", job.name, exc)
            unread.append(job.name)
    return findings, unread


class GitHubError(RuntimeError):
    """GitHub did not answer, or refused."""


def call_github(address: str, method: str = "GET", body: dict | None = None):
    """One request through the `gh` command, which reads the token by itself."""
    command = ["gh", "api", "-X", method, address]
    if body is not None:
        command += ["--input", "-"]
    try:
        done = subprocess.run(
            command, input=None if body is None else json.dumps(body),
            capture_output=True, text=True, check=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        reason = getattr(exc, "stderr", None) or repr(exc)
        raise GitHubError(f"{method} {address}: {reason.strip()}") from exc
    return json.loads(done.stdout) if done.stdout.strip() else {}


# --- keys ---------------------------------------------------------------------

def check_odds_key(session: PoliteSession | None = None) -> Findings:
    """Ask for the list of sports, which costs no credits and reports what is left."""
    settings = f"https://github.com/{ML_REPO}/settings/secrets/actions"
    means = "No prices can be bought, so there are no picks."
    if not odds_api.configured():
        return {"odds-key": Problem(
            title="The odds key is missing",
            happened=f"The secret `{odds_api.ENV_KEY}` is empty or gone.",
            means=means,
            todo=f"Add it again under [Actions secrets]({settings}).",
        )}
    url = f"{odds_api.BASE_URL}/sports/?apiKey={odds_api.api_key()}"
    try:
        _, headers = (session or PoliteSession()).get_with_headers(url, cache=False)
    except FetchError as exc:
        # Only this answer is about the key. Anything else is a bad connection. After
        # its last try the session raises a new error, and the answer is its cause.
        answers = f"{exc} {exc.__cause__}"
        if "HTTP 401" not in answers and "HTTP 403" not in answers:
            log.error("could not check the odds key: %s", exc)
            return {}
        return {"odds-key": Problem(
            title="The odds key is refused",
            happened="The Odds API does not accept our key.",
            means=means,
            todo=(
                "Check the key at https://the-odds-api.com, then save the right one under "
                f"[Actions secrets]({settings})."
            ),
        )}
    budget = odds_api.Budget()
    budget.observe(headers)
    if budget.remaining is None:
        log.error("The Odds API did not say how many credits are left")
        return {}
    if budget.exhausted:
        return {"odds-key": Problem(
            title="Odds credits are running out",
            happened=f"{budget.remaining} of {odds_api.MONTHLY_CREDITS} credits are left.",
            means=(
                f"The daily job stops at {odds_api.DEFAULT_RESERVE}, so new picks stop. Prices "
                "near kickoff go on until 10 are left."
            ),
            todo=(
                "Nothing: the credits come back on the 1st. If this happens every month, the "
                "jobs must buy less."
            ),
        )}
    return {"odds-key": None}


def check_mlflow() -> Findings:
    """Is the database there, and does it name the model that is live?"""
    settings = f"https://github.com/{ML_REPO}/settings/secrets/actions"
    means = "Retrain stops, and the current model stays live. Predictions keep working."
    if not tracking.configured():
        return {"mlflow": Problem(
            title="The MLflow key is missing",
            happened=f"The secret `{tracking.URI_VARIABLE}` is empty or gone.",
            means=means,
            todo=f"Add the connection string from Neon again under [Actions secrets]({settings}).",
        )}
    try:
        tracking.connect()
        named = tracking.live_version()
    except Exception as exc:  # noqa: BLE001 - every database fails in its own way
        # Only the type: a database error can repeat the address it was given.
        log.warning("MLflow could not be read: %s", type(exc).__name__)
        return {"mlflow": Problem(
            title="MLflow can't be reached",
            happened=f"Its database on Neon did not answer ({quoted(type(exc).__name__)}).",
            means=means,
            todo=(
                "Open the project at https://console.neon.tech. If the database works there, its "
                f"password may have changed: save the new one under [Actions secrets]({settings})."
            ),
        )}
    serving = live.read().version
    if named == serving:
        return {"mlflow": None}
    return {"mlflow": Problem(
        title="MLflow names another live model",
        happened=f"MLflow says {quoted(str(named))}, and the site uses {quoted(serving)}.",
        means="Predictions are not affected, but the next Retrain refuses to start.",
        todo=(
            f"Run [Promote a model]({_page(ML_REPO, 'promote-model.yml')}) with the version "
            "that should be live."
        ),
    )}


def repository() -> str:
    return os.environ.get("GITHUB_REPOSITORY") or ML_REPO
