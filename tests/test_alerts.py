"""One issue per problem: opened once, updated in place, closed when it is gone."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from statpitch.ops import alerts
from statpitch.ops.health import Problem

NOW = datetime(2027, 1, 3, 10, 52, tzinfo=UTC)
REPO = "Gaboxqc/statpitch-ml-service"
LATE = Problem("Results are missing", "ENG (3)", "Picks don't settle.", "Open the job.")


class Issues:
    """GitHub's issues, as far as the alerts use them."""

    def __init__(self):
        self.issues: list[dict] = []
        self.comments: list[tuple[int, str]] = []

    def __call__(self, address, method="GET", body=None):
        path, _, query = address.removeprefix(f"repos/{REPO}/issues").partition("?")
        if method == "GET":
            page = int(query.split("page=")[-1])
            still_open = [i for i in self.issues if i["state"] == "open"]
            return still_open[(page - 1) * 100: page * 100]
        if not path:
            return self.add(**body)
        number = int(path.split("/")[1])
        if path.endswith("/comments"):
            self.comments.append((number, body["body"]))
        else:
            self.issues[number - 1].update(body)
        return {}

    def add(self, title="x", body="", author=alerts.AUTHOR, **more) -> dict:
        issue = {
            "number": len(self.issues) + 1, "title": title, "body": body, "state": "open",
            "user": {"login": author}, **more,
        }
        self.issues.append(issue)
        return issue

    def open(self) -> list[str]:
        return [i["title"] for i in self.issues if i["state"] == "open"]


@pytest.fixture
def github():
    return Issues()


def report(github, now=NOW, **findings):
    alerts.report({k.replace("_", "-"): v for k, v in findings.items()}, github, REPO, now)


def test_a_problem_opens_one_issue_for_the_owner(github):
    report(github, results=LATE)
    (issue,) = github.issues
    assert issue["title"] == "Results are missing"
    assert issue["assignees"] == ["Gaboxqc"]
    assert "First seen 3 January at 10:52 UTC" in issue["body"] and "1 check." in issue["body"]
    for text in ("ENG (3)", "Picks don't settle.", "Open the job."):
        assert text in issue["body"]


def test_a_second_run_updates_that_issue_without_a_comment(github):
    report(github, results=LATE)
    worse = Problem("Results are missing", "ENG (9)", "m", "t")
    report(github, NOW + timedelta(days=1), results=worse)
    (issue,) = github.issues
    assert "ENG (9)" in issue["body"] and "ENG (3)" not in issue["body"]
    assert "First seen 3 January" in issue["body"]
    assert "last seen 4 January at 10:52 UTC, 2 checks." in issue["body"]
    assert github.comments == []


def test_different_problems_get_different_issues(github):
    report(github, results=LATE, mlflow=Problem("MLflow", "a", "b", "c"))
    assert github.open() == ["Results are missing", "MLflow"]


def test_an_issue_closes_when_the_problem_is_gone_and_a_new_one_opens_if_it_returns(github):
    report(github, results=LATE)
    report(github, results=None)
    assert github.open() == []
    assert github.comments == [
        (1, "The check on 3 January at 10:52 UTC no longer finds this problem.")
    ]
    report(github, results=LATE)
    assert len(github.issues) == 2 and github.open() == ["Results are missing"]


def test_an_issue_stays_when_the_check_could_not_look(github):
    report(github, results=LATE)
    before = github.issues[0]["body"]
    report(github, mlflow=None)
    assert github.open() == ["Results are missing"] and github.issues[0]["body"] == before


def test_healthy_checks_touch_nothing(github):
    report(github, results=None, mlflow=None)
    assert github.issues == [] and github.comments == []


def test_somebody_elses_issue_with_our_mark_is_left_alone(github):
    copied = alerts.body("results", LATE, NOW, NOW, 1)
    github.add("Mine", copied, author="stranger")
    github.add("No text", None, author="stranger")
    report(github, results=LATE)
    assert github.issues[0]["body"] == copied and len(github.issues) == 3
    report(github, results=None)
    assert github.open() == ["Mine", "No text"]


def test_a_mark_inside_the_text_is_not_a_mark(github):
    """Text from ESPN ends up in the body, never in the first line."""
    github.add("Other", "hello\n" + alerts.body("results", LATE, NOW, NOW, 1))
    report(github, results=None)
    assert github.open() == ["Other"]


def test_ours_is_found_behind_a_page_of_other_issues(github):
    for _ in range(150):
        github.add("noise", "", author="stranger")
    report(github, results=LATE)
    report(github, results=LATE)
    assert len(github.issues) == 151


def test_a_planted_problem_never_touches_a_real_issue(github):
    report(github, results=LATE)
    report(github, test_results=LATE)
    report(github, test_results=LATE)
    assert github.open() == ["Results are missing", "[Test] Results are missing"]
    assert "2 checks" in github.issues[1]["body"] and "1 check." in github.issues[0]["body"]
    alerts.close_tests(github, REPO, NOW)
    assert github.open() == ["Results are missing"]
