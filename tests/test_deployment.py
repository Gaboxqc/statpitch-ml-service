"""Deployment contracts (render.yaml, .github/workflows).

Configuration files are not exercised by anything else in this suite, so the
mistakes in them surface in production or not at all. These tests cover the ones
that fail quietly rather than loudly:

* a serving import that pulls in the training stack — the deploy builds a
  dependency file that no longer covers it
* a ledger write on an ephemeral disk — it succeeds, then disappears
* a workflow that cancels itself mid-append
* a cron hour that no longer matches the slot the job compares against
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from statpitch.ops import health

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
RENDER = ROOT / "render.yaml"


@pytest.fixture(scope="module")
def render() -> str:
    return RENDER.read_text(encoding="utf-8")


def _workflow(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


# --- the serving dependency split ---------------------------------------------

def test_serving_imports_nothing_outside_the_serving_requirements():
    """The check that makes requirements-serving.txt safe to keep slim.

    The deployed image installs the serving subset, so an import added to a
    request path without a matching dependency would build fine and fail at
    startup. Run in a subprocess because the rest of this suite has already
    imported the training stack into this interpreter.
    """
    probe = (
        "import sys, statpitch.serving.app;"
        "heavy = [m for m in ('xgboost','shap','optuna','sklearn','cloudscraper',"
        "'bs4','lxml','requests') if m in sys.modules];"
        "print(','.join(heavy))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, cwd=ROOT, check=True,
    )
    assert out.stdout.strip() == "", (
        f"serving now imports {out.stdout.strip()}; add it to "
        "requirements-serving.txt or keep it off the request path"
    )


def test_the_serving_requirements_cover_what_serving_needs():
    text = (ROOT / "requirements-serving.txt").read_text(encoding="utf-8")
    for package in ("fastapi", "uvicorn", "pydantic", "pandas", "pyarrow", "scipy"):
        assert package in text


def test_render_builds_from_the_serving_subset(render):
    assert "requirements-serving.txt" in render
    assert "pip install -r requirements.txt" not in render


# --- pinned versions ----------------------------------------------------------

def _declared(name: str) -> list[Requirement]:
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    stripped = (line.split("#")[0].strip() for line in lines)
    return [Requirement(line) for line in stripped if line]


def _pinned(name: str) -> dict[str, set[str]]:
    """Package to exact versions. Several when they differ by platform."""
    pins: dict[str, set[str]] = {}
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith((" ", "#")):
            continue
        requirement = Requirement(line.removesuffix("\\").strip())
        (spec,) = requirement.specifier
        assert spec.operator == "==", f"{name}: {line} is not an exact version"
        pins.setdefault(canonicalize_name(requirement.name), set()).add(spec.version)
    return pins


@pytest.mark.parametrize("stem", ["requirements", "requirements-serving"])
def test_every_declared_package_is_pinned_inside_its_range(stem):
    """Catches a requirements.in edit whose list was never regenerated.

    The install would succeed without the new package and fail at import time,
    in a scheduled job or on Render rather than here.
    """
    pins = _pinned(f"{stem}.txt")
    for requirement in _declared(f"{stem}.in"):
        versions = pins.get(canonicalize_name(requirement.name))
        assert versions, f"{requirement.name} is missing from {stem}.txt; regenerate it"
        for version in versions:
            assert version in requirement.specifier, (
                f"{stem}.txt pins {requirement.name} {version}, outside "
                f"{requirement.specifier}; regenerate it"
            )


def test_serving_uses_the_same_versions_as_the_jobs():
    """The jobs write the parquet artifacts the API reads."""
    full = _pinned("requirements.txt")
    for name, versions in _pinned("requirements-serving.txt").items():
        assert versions <= full.get(name, set()), name


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_every_workflow_installs_only_the_pinned_list(path):
    installs = re.findall(r"pip install (.+)", path.read_text(encoding="utf-8"))
    # Once per job of the workflow that installs anything.
    assert installs
    assert installs == ["-r requirements.txt", "-e . --no-deps"] * (len(installs) // 2)


def test_render_names_a_full_python_version(render):
    """Render's docs require major.minor.patch in PYTHON_VERSION."""
    version = re.search(r'PYTHON_VERSION\n(?:\s+#.*\n)*\s+value: "(.+?)"', render).group(1)
    assert re.fullmatch(r"3\.11\.\d+", version)


# --- the Docker image -----------------------------------------------------------

@pytest.fixture(scope="module")
def dockerfile() -> str:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_the_image_is_built_and_started_like_render(render, dockerfile):
    """Render does not use the image, so nothing else would notice them drift apart."""
    version = re.search(r'value: "(3\.\d+\.\d+)"', render).group(1)
    assert f"FROM python:{version}-slim\n" in dockerfile

    build = re.search(r"buildCommand: (.+)", render).group(1).split(" && ")
    installs = re.findall(r"RUN (pip install .+)", dockerfile)
    assert [line.replace("--no-cache-dir ", "") for line in installs] == build

    start = re.search(r"startCommand: (.+)", render).group(1).replace("$PORT", "8000")
    command = json.loads(re.search(r"^CMD (\[.+\])$", dockerfile, re.M).group(1))
    assert command == start.split()


def test_the_image_runs_read_only_and_without_admin_rights(dockerfile):
    assert "STATPITCH_READ_ONLY=1" in dockerfile
    assert dockerfile.index("\nUSER api\n") < dockerfile.index("\nCMD ")


def test_only_named_files_can_enter_the_image(dockerfile):
    """An image can be shared, and a local folder holds a .env with keys."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*"

    copies = re.findall(r"^(?:COPY|ADD) .+$", dockerfile, re.M)
    copied = {source for line in copies for source in line.split()[1:-1]}
    assert {rule[1:] for rule in rules if rule.startswith("!")} == copied


def test_the_container_reaches_this_computer_only():
    """The API has no login, so the port must not be open to the whole network."""
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    ports = re.findall(r'^ +- "(.+:\d+)"$', compose, re.M)
    assert ports == ["127.0.0.1:8001:8000"]


def test_the_container_check_reads_the_data_fields_of_health(dockerfile):
    from statpitch.serving.app import health as health_route

    check = re.search(r"^HEALTHCHECK .+?^  CMD (.+?)$", dockerfile, re.M | re.S).group(1)
    fields = set(re.findall(r"h\['(\w+)'\]", check))
    assert fields == {"ready", "goal_model_version", "results_through"}
    assert fields <= set(health_route())


def test_ci_starts_the_container_with_the_documented_command():
    command = "docker compose up --build"
    assert f"run: {command} --wait\n" in _workflow("ci.yml")
    assert f"\n{command}\n" in (ROOT / "README.md").read_text(encoding="utf-8")


# --- the ephemeral disk -------------------------------------------------------

def test_render_runs_the_api_read_only(render):
    """A free-plan disk is ephemeral; a write succeeds and then vanishes."""
    assert "STATPITCH_READ_ONLY" in render


def test_a_read_only_ledger_refuses_to_append(tmp_path, monkeypatch):
    from statpitch.decision import clv_tracker as clv

    monkeypatch.setenv("STATPITCH_READ_ONLY", "1")
    ledger = clv.BetLedger(tmp_path / "bet_ledger.jsonl")
    entry = clv.flag(
        fixture_id="f", competition_id="ENG.PL", selection="1x2_home",
        market_family="1x2", odds_taken=2.0,
        price_source=clv.PriceSource.CONSENSUS, p_model=0.5, q_fair=0.5,
        grade="C", stake_fraction=0.0, kelly_lambda=0.25, w=0.0,
        config_version="test",
    )
    with pytest.raises(clv.LedgerError, match="read-only"):
        ledger.append(entry)


def test_a_read_only_ledger_refuses_to_rewrite(tmp_path, monkeypatch):
    from statpitch.decision import clv_tracker as clv

    monkeypatch.setenv("STATPITCH_READ_ONLY", "1")
    with pytest.raises(clv.LedgerError, match="read-only"):
        clv.BetLedger(tmp_path / "bet_ledger.jsonl").rewrite()


def test_a_read_only_ledger_still_reads(tmp_path, monkeypatch):
    """Refusing writes must not disable /clv/report and /ledger."""
    from statpitch.decision import clv_tracker as clv

    path = tmp_path / "bet_ledger.jsonl"
    path.write_text("", encoding="utf-8")
    monkeypatch.setenv("STATPITCH_READ_ONLY", "1")
    assert clv.BetLedger(path).entries == []


def test_writes_are_allowed_by_default(tmp_path, monkeypatch):
    """The scheduled job owns the ledger and must not be locked out."""
    from statpitch.decision import clv_tracker as clv

    monkeypatch.delenv("STATPITCH_READ_ONLY", raising=False)
    assert clv.BetLedger(tmp_path / "bet_ledger.jsonl").read_only is False


def test_asking_for_a_writable_ledger_on_a_read_only_host_is_refused(
    tmp_path, monkeypatch
):
    """The environment is a floor, not a default.

    Honouring `read_only=False` here would let one call site opt out of a guard
    the host set for the whole process, and the write would then succeed and
    vanish — which is the failure the flag exists to prevent. Ignoring the
    argument silently would be no better: this project's bugs have almost all
    been confident wrong answers rather than errors.
    """
    from statpitch.decision import clv_tracker as clv

    monkeypatch.setenv("STATPITCH_READ_ONLY", "1")
    with pytest.raises(clv.LedgerError, match="STATPITCH_READ_ONLY"):
        clv.BetLedger(tmp_path / "bet_ledger.jsonl", read_only=False)


def test_an_explicit_flag_still_works_where_the_host_allows_writes(
    tmp_path, monkeypatch
):
    """Nothing is taken away from a caller running somewhere writes survive."""
    from statpitch.decision import clv_tracker as clv

    monkeypatch.delenv("STATPITCH_READ_ONLY", raising=False)
    assert clv.BetLedger(tmp_path / "a.jsonl", read_only=False).read_only is False
    assert clv.BetLedger(tmp_path / "b.jsonl", read_only=True).read_only is True


def test_the_flag_can_tighten_but_not_loosen(tmp_path, monkeypatch):
    """read_only=True is always honoured; only the relaxing direction is barred."""
    from statpitch.decision import clv_tracker as clv

    monkeypatch.setenv("STATPITCH_READ_ONLY", "1")
    assert clv.BetLedger(tmp_path / "c.jsonl", read_only=True).read_only is True


# --- the workflows ------------------------------------------------------------

#: Every workflow that writes to the repository. The guarantees below are about
#: not losing work between doing it and pushing it, which is a property of
#: committing, not of the ledger specifically.
COMMITTING_WORKFLOWS = [
    "flag-card.yml", "settle-ledger.yml", "refresh-fixtures.yml", "capture-odds.yml",
    "refresh-results.yml", "retrain.yml", "closing-odds.yml", "promote-model.yml",
    "write-explanations.yml",
]


@pytest.mark.parametrize(
    "name",
    ["ci.yml", "flag-card.yml", "settle-ledger.yml", "refresh-fixtures.yml",
     "capture-odds.yml", "refresh-results.yml", "retrain.yml", "closing-odds.yml",
     "promote-model.yml", "health-check.yml", "write-explanations.yml"],
)
def test_every_workflow_pins_a_python_version(name):
    assert 'python-version: "3.11"' in _workflow(name)


@pytest.mark.parametrize("name", ["flag-card.yml", "settle-ledger.yml"])
def test_ledger_workflows_never_cancel_themselves(name):
    """A run cancelled between the append and the push loses the entry silently.

    The runner is destroyed with the file on it, and no later run can tell the
    work happened.
    """
    text = _workflow(name)
    assert "cancel-in-progress: false" in text
    assert "group: ledger" in text


@pytest.mark.parametrize("name", ["flag-card.yml", "settle-ledger.yml"])
def test_ledger_workflows_share_one_concurrency_group(name):
    """Flagging and settling must not interleave on the same file."""
    assert re.search(r"concurrency:\s*\n\s*group: ledger", _workflow(name))


@pytest.mark.parametrize("name", ["settle-ledger.yml"])
def test_the_cron_hour_matches_the_slot_the_job_is_told_about(name):
    """The one duplicated value in these files.

    The job compares its real start time against this slot to decide whether the
    run drifted. If the cron hour is changed and the derived slot is not, every
    run reports itself as hours late — or worse, an hour early, and the drift
    check stops meaning anything.
    """
    text = _workflow(name)
    cron_hour = int(re.search(r'cron: "0 (\d+) \* \* \*"', text).group(1))
    slot_hour = int(re.search(r"date -u \+%Y-%m-%dT(\d+):00:00", text).group(1))
    assert cron_hour == slot_hour


@pytest.mark.parametrize("name", ["settle-ledger.yml"])
def test_only_a_scheduled_run_is_given_a_nominal_slot(name):
    """A dispatched run is neither early nor late.

    Deriving a slot for one produced a drift warning that was correct about the
    arithmetic and meaningless about the run, on the very first manual trigger.
    A warning that fires when nothing is wrong teaches the reader to skip it on
    the scheduled path, where it is the only thing standing between a mislabelled
    snapshot and the CLV series.
    """
    assert "if: github.event_name == 'schedule'" in _workflow(name)


@pytest.mark.parametrize("name", ["settle-ledger.yml"])
def test_the_slot_flag_is_omitted_rather_than_passed_empty(name):
    """Omitted, not empty — a choice rather than a necessity.

    `--scheduled-for ""` happens to be harmless today: argparse hands the job an
    empty string, which is falsy, so it reads as "no slot". That is one `if` away
    from ceasing to be true, and the invocation in the log would still name a
    flag the run had no value for. Omitting depends on nothing.

    The tolerance itself is asserted in `test_jobs.py` rather than described
    here, since a claim about behaviour belongs in a test that runs it.
    """
    text = _workflow(name)
    assert "${SLOT:+--scheduled-for $SLOT}" in text
    assert '--scheduled-for "${{ steps.slot.outputs.at }}"' not in text


@pytest.mark.parametrize("name", ["settle-ledger.yml"])
def test_the_slot_reaches_the_shell_through_an_environment_variable(name):
    """Workflow expressions are interpolated before the shell sees them.

    Routing through `env:` keeps the value a value. It is our own `date` output
    today, but the habit is what stops the next one being someone else's input.
    """
    assert "SLOT: ${{ steps.slot.outputs.at }}" in _workflow(name)


def test_a_job_run_without_a_slot_reports_no_drift():
    """The other half of the same contract, on the Python side."""
    from datetime import UTC, datetime

    from statpitch.ops import jobs

    result = jobs.flag_card(now=datetime(2026, 8, 7, 3, 19, tzinfo=UTC))
    assert result.warnings == []


def test_settlement_is_scheduled_before_the_capture_that_starts_flagging():
    """A day's results should land before that day's card is built."""
    settle = int(re.search(r'cron: "0 (\d+)', _workflow("settle-ledger.yml")).group(1))
    capture = int(re.search(r'cron: "0 (\d+)', _workflow("capture-odds.yml")).group(1))
    assert settle < capture


@pytest.mark.parametrize("name", ["flag-card.yml", "settle-ledger.yml"])
def test_the_ledger_is_checked_before_it_is_committed(name):
    text = _workflow(name)
    assert text.index("check_append_only.py --uncommitted") < text.index("git commit")


@pytest.mark.parametrize("name", COMMITTING_WORKFLOWS)
def test_a_committing_workflow_asks_for_write_permission(name):
    assert "contents: write" in _workflow(name)


@pytest.mark.parametrize("name", COMMITTING_WORKFLOWS)
def test_the_push_rebases_rather_than_forces(name):
    """The ledger's value is that earlier entries are never rewritten, and
    `live_odds.parquet` is append-only for the same reason: a price that has
    moved cannot be re-fetched, so a force push would destroy evidence."""
    text = _workflow(name)
    assert "--rebase" in text
    assert "--force" not in text


@pytest.mark.parametrize("name", ["flag-card.yml", "settle-ledger.yml"])
def test_the_workflows_call_the_tested_module_not_inline_logic(name):
    """Logic in a YAML step cannot be unit-tested, so there is none."""
    assert "python -m statpitch.ops.jobs" in _workflow(name)


def test_ci_runs_both_the_linter_and_the_suite():
    text = _workflow("ci.yml")
    assert "ruff check" in text
    assert "pytest" in text


def test_ci_may_cancel_itself_because_it_writes_nothing():
    assert "cancel-in-progress: true" in _workflow("ci.yml")


def _jobs_ci_waits_for() -> set[str]:
    block = re.search(
        r"^  workflow_run:\n    workflows:\n((?:      - .+\n)+)", _workflow("ci.yml"), re.M
    )
    assert block, "ci.yml no longer starts after the scheduled jobs"
    return set(re.findall(r"- (.+)", block.group(1)))


@pytest.mark.parametrize("name", ["refresh-fixtures.yml", "retrain.yml"])
def test_the_match_list_is_never_rebuilt_without_the_odds_key(name):
    """The retrain did, and dropped 32 FA Cup matches from the list."""
    step = next(
        s for s in _workflow(name).split("      - name: ") if "ops.jobs refresh_fixtures" in s
    )
    assert "STATPITCH_ODDS_API_KEY: ${{ secrets.STATPITCH_ODDS_API_KEY }}" in step


def test_a_failed_odds_purchase_keeps_the_free_prices_and_still_turns_the_job_red():
    """It showed green, so a refused key would have looked like days without picks."""
    text = _workflow("capture-odds.yml")
    step = text.split("- name: Capture prices from The Odds API")[1].split("- name:")[0]
    assert "id: paid\n" in step and "continue-on-error: true" in step
    last = text.split("- name: ")[-1]
    assert "if: steps.paid.outcome == 'failure'" in last and "exit 1" in last
    assert "git commit -m" not in last


# --- the written explanations -----------------------------------------------------

def test_the_ai_model_runs_where_nothing_can_be_written():
    """A program and a model from outside run there, on a machine with our token."""
    text = _workflow("write-explanations.yml")
    write, save = text.split("\njobs:\n")[1].split("\n  save:\n")
    assert "permissions:\n  contents: read\n" in text.split("\njobs:\n")[0]
    assert "llama-server" in write and "llama-server" not in save
    assert "persist-credentials: false" in write
    assert ": write" not in write and "secrets." not in text
    assert save.index("write_explanations.py save") < save.index("git commit -m")


def test_the_ai_model_and_its_program_are_checked_before_they_run():
    write = _workflow("write-explanations.yml").split("\n  save:\n")[0]
    assert write.count("sha256sum --check") == 2
    assert write.rindex("sha256sum --check") < write.index('llama/llama-server"')


def test_texts_are_written_after_every_job_that_changes_the_predictions():
    changing = {
        re.search(r"^name: (.+)$", text, re.M).group(1)
        for p in WORKFLOWS.glob("*.y*ml")
        if "data/processed/predictions.parquet" in (text := p.read_text(encoding="utf-8"))
    }
    listed = re.search(r"workflows: \[(.+)\]", _workflow("write-explanations.yml")).group(1)
    assert set(listed.split(", ")) == changing


# --- the health check -----------------------------------------------------------

def _other_workflows() -> dict[str, str]:
    """File name to text, of every workflow the health check has to watch."""
    return {
        p.name: p.read_text(encoding="utf-8")
        for p in WORKFLOWS.glob("*.y*ml") if p.name != "health-check.yml"
    }


def test_every_workflow_is_watched():
    """Found by the files, so a new job can't be forgotten."""
    names = {f: re.search(r"^name: (.+)$", t, re.M).group(1) for f, t in _other_workflows().items()}
    assert {j.file: j.name for j in health.JOBS if j.repo == health.ML_REPO} == names
    block = _workflow("health-check.yml").split("    types: [completed]")[0]
    assert set(re.findall(r"^      - (.+)$", block, re.M)) == set(names.values())


def test_every_scheduled_job_has_a_limit_that_fits_its_schedule():
    texts = _other_workflows()
    for job in health.JOBS:
        if job.repo != health.ML_REPO:
            continue
        cron = re.search(r'cron: "(.+?)"', texts[job.file])
        if cron is None:
            # These have no schedule of their own: they follow a daily job.
            follows = job.file in ("flag-card.yml", "write-explanations.yml")
            assert job.every == (health.DAILY if follows else None)
            continue
        _, _, day, _, weekday = cron.group(1).split()
        expected = (
            health.WEEKLY if weekday != "*" else health.MONTHLY if day != "*" else health.DAILY
        )
        assert job.every == expected, job.file


def test_the_health_check_can_write_issues_and_nothing_else():
    text = _workflow("health-check.yml")
    assert re.findall(r"^  (\w[\w-]*): (read|write)$", text, re.M) == [
        ("contents", "read"), ("actions", "read"), ("issues", "write"),
    ]
    assert "persist-credentials: false" in text and "git push" not in text


def test_the_health_check_never_runs_twice_at_once_and_reads_the_newest_data():
    text = _workflow("health-check.yml")
    assert "group: health\n  cancel-in-progress: false" in text
    assert "ref: main" in text


def test_the_health_check_starts_after_a_failure_not_after_every_job():
    listed = re.search(r"fromJSON\('(\[.+?\])'\)", _workflow("health-check.yml")).group(1)
    assert tuple(json.loads(listed)) == health.FAILED


def test_ci_runs_after_every_workflow_that_pushes():
    """GitHub starts no CI for a commit pushed with a job's own token.

    A retrain left `main` failing for eight hours on 2026-12-24 that way. Found
    by what each file does, not from a list here, so a new job cannot be missed.
    """
    pushing = {
        re.search(r"^name: (.+)$", text, re.M).group(1)
        for text in (p.read_text(encoding="utf-8") for p in WORKFLOWS.glob("*.y*ml"))
        if "git push" in text
    }
    assert pushing
    assert _jobs_ci_waits_for() == pushing


def test_every_ci_job_skips_when_the_scheduled_job_committed_nothing():
    jobs = _workflow("ci.yml").split("\njobs:\n")[1]
    skip = (
        "    if: github.event_name != 'workflow_run' "
        "|| github.event.workflow_run.head_sha != github.sha\n"
    )
    assert jobs.count(skip) == len(re.findall(r"^  \w[\w-]*:$", jobs, re.M))


def test_a_scheduled_job_cannot_cancel_a_real_ci_run():
    """Its CI run counts as one on `main`, so sharing that group would cancel it."""
    assert "group: ci-${{ github.event.workflow_run.id || github.ref }}" in _workflow("ci.yml")


def test_no_ci_job_can_write_to_the_repository():
    """A run started by another workflow can be handed a token that writes."""
    text = _workflow("ci.yml")
    jobs = text.split("\njobs:\n")[1]
    read_only = "    permissions:\n      contents: read\n"
    assert jobs.count(read_only) == len(re.findall(r"^  \w[\w-]*:$", jobs, re.M))
    assert ": write" not in text


# --- the saved predictions ------------------------------------------------------

def test_every_job_that_changes_predictions_saves_them_first():
    """Found by what each file commits, so a new job cannot be missed."""
    jobs = {
        p.name: text
        for p in WORKFLOWS.glob("*.y*ml")
        if "data/processed/predictions.parquet" in (text := p.read_text(encoding="utf-8"))
    }
    assert len(jobs) == 4
    for name, text in jobs.items():
        assert text.index("scripts/save_predictions.py") < text.index("git commit -m"), name
        added = text.index("git add data/live/predictions")
        assert added < text.index("git diff --cached --quiet"), name


def test_every_job_that_adds_to_the_record_checks_it_before_committing():
    jobs = [t for p in WORKFLOWS.glob("*.y*ml") if "git add data/live" in (t := p.read_text())]
    assert len(jobs) == 6
    for text in jobs:
        assert text.index("check_append_only.py --uncommitted") < text.index("git commit -m")


def test_finished_matches_are_scored_when_their_results_arrive():
    text = _workflow("refresh-results.yml")
    assert text.index("jobs refresh_results") < text.index("scripts/score_predictions.py")
    assert text.index("scripts/score_predictions.py") < text.index("git commit -m")
    assert text.index("git add data/live/scores") < text.index("git diff --cached --quiet")


def test_a_scoring_failure_keeps_the_results_and_still_turns_the_job_red():
    text = _workflow("refresh-results.yml")
    step = text.split("- name: Score finished matches")[1].split("- name:")[0]
    assert "id: score\n" in step
    assert "continue-on-error: true" in step
    last = text.split("- name: ")[-1]
    assert "if: steps.score.outcome == 'failure'" in last
    assert "exit 1" in last


def test_ci_checks_the_whole_history_for_edited_lines():
    job = _workflow("ci.yml").split("\n  security:\n")[1]
    assert "fetch-depth: 0" in job
    assert "run: python scripts/check_append_only.py\n" in job


# --- render ------------------------------------------------------------------

def test_render_stays_on_the_free_plan(render):
    """NFR-1: the zero-cost constraint is binding."""
    assert "plan: free" in render


def test_render_health_check_points_at_a_real_route(render):
    from statpitch.serving.app import app

    path = re.search(r"healthCheckPath: (\S+)", render).group(1)
    assert path in {r.path for r in app.routes}


def test_render_starts_the_app_that_exists(render):
    assert "statpitch.serving.app:app" in render


def test_render_runs_a_single_worker(render):
    """512 MB, and the Elo table expands per process."""
    assert "--workers 1" in render


def test_the_cold_start_caveat_is_documented_not_hidden():
    """Free instances spin down after ~15 minutes; the next request pays for it.

    NFR-2's 200ms budget describes the warm path. Claiming it end-to-end without
    naming the cold start would be the kind of number this project has spent the
    whole build refusing to publish.
    """
    doc = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "cold start" in doc.lower()
    assert "spin" in doc.lower()


# --- the odds capture (Plan §4 Phase E) ---------------------------------------

def test_the_odds_capture_never_cancels_itself():
    """A run cancelled between the append and the push loses that capture.

    `live_odds.parquet` is append-only and a price that has moved cannot be
    re-fetched, so the lost capture is unrecoverable rather than merely delayed.
    """
    assert "cancel-in-progress: false" in _workflow("capture-odds.yml")


def test_a_second_closing_odds_run_sees_what_the_first_one_saved():
    """The timer and the backup schedule can both start it. On the commit it was
    started for, a run that waited would miss those prices and buy them again."""
    text = _workflow("closing-odds.yml")
    assert "ref: main" in text
    assert "group: closing-odds\n  cancel-in-progress: false" in text


def test_a_new_months_closing_odds_file_is_committed():
    """A plain `git diff` doesn't list a file git has never seen."""
    text = _workflow("closing-odds.yml")
    assert text.index("git add data/live/closing_odds") < text.index("git diff --cached --quiet")


def test_closing_odds_do_not_redeploy_the_api():
    assert "[skip render]" in _workflow("closing-odds.yml")


def test_ci_tests_the_odds_timer():
    assert "node --test ops/odds-timer/worker.test.mjs" in _workflow("ci.yml")


def test_the_odds_capture_runs_daily_not_weekly():
    """A fixture list changes on the scale of days; a price does not.

    The only measurement this project has shown to work is the difference
    between two prices for the same selection, and the capture used to happen
    weekly on a Monday inside refresh_fixtures — neither the Friday baseline
    MODEL_CARD §5 is defined on nor anything near a kickoff.
    """
    cron = re.search(r'cron: "(.+?)"', _workflow("capture-odds.yml")).group(1)
    assert cron.endswith("* * *"), f"not a daily schedule: {cron}"


def test_picks_are_recorded_only_after_a_capture_that_worked():
    """On its own schedule it could run first, and record yesterday's prices."""
    text = _workflow("flag-card.yml")
    capture = re.search(r"^name: (.+)$", _workflow("capture-odds.yml"), re.M).group(1)
    assert f"workflows: [{capture}]" in text
    assert "github.event.workflow_run.conclusion == 'success'" in text
    assert "schedule:" not in text
    # The card that capture just pushed, not the commit this run was started for.
    assert "ref: main" in text


def test_the_capture_rebuilds_the_card_it_just_repriced():
    """Otherwise flag-card would size today's bets from yesterday's prices."""
    text = _workflow("capture-odds.yml")
    assert text.index("collect_live_odds.py") < text.index("build_card.py")


def test_a_capture_of_chosen_competitions_leaves_the_leagues_alone():
    """Newer free rows have no Pinnacle price, so they would hide the day's picks.
    The input reaches the shell as a variable, never as part of the script."""
    text = _workflow("capture-odds.yml")
    free_step = "run: python scripts/collect_live_odds.py"
    assert "if: ${{ !inputs.competitions }}\n        " + free_step in text
    assert text.count("inputs.competitions") == 2
    assert "ONLY: ${{ inputs.competitions }}" in text


def test_refresh_commits_every_artifact_it_writes():
    """It listed three while refresh_fixtures wrote seven.

    Each scheduled run produced a capture of live odds, a rebuilt card and a
    fresh club map, then threw all three away — so the append-only odds series
    could never start.
    """
    text = _workflow("refresh-fixtures.yml")
    for artifact in (
        "fixtures.parquet", "predictions.parquet", "explanations.parquet",
        "reasons.parquet", "live_odds.parquet", "card.parquet", "fixture_odds_map.json",
    ):
        assert artifact in text, artifact


def test_the_cup_key_reaches_the_fixture_rebuild():
    """Absent, the six cups it covers silently have no fixtures."""
    assert "STATPITCH_ODDS_API_KEY" in _workflow("refresh-fixtures.yml")


# --- results reach the model --------------------------------------------------

def test_results_are_fetched_daily_and_before_settlement():
    """Nothing fetched them once, and every downstream job stayed green."""
    minute, hour = re.search(
        r'cron: "(\d+) (\d+) \* \* \*"', _workflow("refresh-results.yml")
    ).groups()
    settle = int(re.search(r'cron: "0 (\d+)', _workflow("settle-ledger.yml")).group(1))
    assert int(hour) < settle
    assert f"T{int(hour):02d}:{minute}:00" in _workflow("refresh-results.yml")


def test_new_results_reach_the_predictions_the_same_day():
    text = _workflow("refresh-results.yml")
    assert text.index("jobs refresh_results") < text.index("precompute_predictions.py")


def test_a_retrain_fetches_results_before_it_trains():
    text = _workflow("retrain.yml")
    assert text.index("jobs refresh_results") < text.index("train.py --gate")


@pytest.mark.parametrize("name", [
    "refresh-results.yml", "refresh-fixtures.yml", "retrain.yml", "promote-model.yml",
])
def test_the_reasons_are_committed_with_the_predictions(name):
    """Reasons of an older run would explain numbers that are no longer shown."""
    assert "data/processed/reasons.parquet" in _workflow(name)


@pytest.mark.parametrize(
    "name", ["refresh-results.yml", "refresh-fixtures.yml", "retrain.yml"]
)
def test_the_rating_snapshot_is_committed_with_the_predictions(name):
    """They come from one model run; shipping one alone serves two models."""
    text = _workflow(name)
    assert "predictions.parquet" in text
    assert "rating_snapshot.json" in text


def test_only_the_model_jobs_and_the_health_check_receive_the_mlflow_secret():
    """It gives full access to the database, so no other step or job gets it.
    The daily predictions least of all: they must run with MLflow down.
    The health check needs it to compare the live model with `live.json`
    (decision 001)."""
    uses = {
        path.name: text.count("secrets.MLFLOW_TRACKING_URI")
        for path in WORKFLOWS.glob("*.yml")
        if "MLFLOW" in (text := path.read_text(encoding="utf-8"))
    }
    assert uses == {"retrain.yml": 2, "promote-model.yml": 2, "health-check.yml": 1}
    step = _workflow("retrain.yml").split("- name: Train and gate")[1].split("- name:")[0]
    assert "secrets.MLFLOW_TRACKING_URI" in step
