"""One GitHub issue per problem: opened, updated, and closed when it is gone.

The first line of an issue is a hidden mark that names the check. Anyone can open
an issue in a public repository, so a mark counts only when the job itself wrote
the issue.

A repeat edits the issue and adds no comment, because each comment sends an
e-mail and a job can fail every 30 minutes.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from statpitch.ops.health import Findings, Problem, when

log = logging.getLogger(__name__)

#: Who GitHub names as the author when a job uses its own token.
AUTHOR = "github-actions[bot]"

#: Planted problems have their own names, so they never touch a real issue.
TEST = "test-"

#: `call(address, method, body)`, like `health.call_github`.
Call = Callable[..., object]

_MARK = re.compile(r"\A<!-- statpitch-alert ([\w-]+) first=(\S+) checks=(\d+) -->")

#: 100 issues a page. A flood of other people's issues must not hide ours for good,
#: nor keep the job reading for ever.
_PAGES = 20


@dataclass(frozen=True)
class Open:
    number: int
    first: datetime
    checks: int


def body(key: str, problem: Problem, first: datetime, now: datetime, checks: int) -> str:
    return (
        f"<!-- statpitch-alert {key} first={first.astimezone(UTC).isoformat(timespec='seconds')} "
        f"checks={checks} -->\n"
        f"{problem.happened}\n\n"
        f"**What it means:** {problem.means}\n\n"
        f"**What to do:** {problem.todo}\n\n"
        f"First seen {when(first)}, last seen {when(now)}, "
        f"{checks} {'check' if checks == 1 else 'checks'}. "
        "This issue is updated by the Health check job, and closes itself when the problem is gone."
    )


def opened(call: Call, repo: str) -> dict[str, list[Open]]:
    """Our open issues by check, oldest first."""
    found: dict[str, list[Open]] = {}
    for page in range(1, _PAGES + 1):
        listed = call(f"repos/{repo}/issues?state=open&direction=asc&per_page=100&page={page}")
        assert isinstance(listed, list)
        for issue in listed:
            mark = _MARK.match(issue["body"] or "")
            if mark and issue["user"]["login"] == AUTHOR and "pull_request" not in issue:
                key, first, checks = mark.groups()
                found.setdefault(key, []).append(
                    Open(issue["number"], datetime.fromisoformat(first), int(checks))
                )
        if len(listed) < 100:
            break
    return found


def report(findings: Findings, call: Call, repo: str, now: datetime) -> None:
    """Bring the issues in line with the findings.

    A check that is not in `findings` could not look, so its issue stays as it is.
    """
    existing = opened(call, repo)
    for key, problem in findings.items():
        issues = existing.get(key, [])
        if problem is None:
            for issue in issues:
                _close(issue, call, repo, now)
        elif issues:
            issue = issues[0]
            call(f"repos/{repo}/issues/{issue.number}", "PATCH", {
                "title": _title(key, problem),
                "body": body(key, problem, issue.first, now, issue.checks + 1),
            })
            log.info("updated issue %d: %s", issue.number, problem.title)
        else:
            call(f"repos/{repo}/issues", "POST", {
                "title": _title(key, problem),
                "body": body(key, problem, now, now, 1),
                "assignees": [repo.split("/")[0]],
            })
            log.info("opened an issue: %s", problem.title)


def close_tests(call: Call, repo: str, now: datetime) -> None:
    """Close what a pretend run opened."""
    for key, issues in opened(call, repo).items():
        if key.startswith(TEST):
            for issue in issues:
                _close(issue, call, repo, now)


def _title(key: str, problem: Problem) -> str:
    return f"[Test] {problem.title}" if key.startswith(TEST) else problem.title


def _close(issue: Open, call: Call, repo: str, now: datetime) -> None:
    address = f"repos/{repo}/issues/{issue.number}"
    call(f"{address}/comments", "POST", {
        "body": f"The check on {when(now)} no longer finds this problem.",
    })
    call(address, "PATCH", {"state": "closed", "state_reason": "completed"})
    log.info("closed issue %d", issue.number)
