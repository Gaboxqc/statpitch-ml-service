"""Fail if a line in `data/live/` or a recorded pick was ever changed or removed.

    python scripts/check_append_only.py              # every commit up to HEAD
    python scripts/check_append_only.py --uncommitted  # what a job is about to commit

These files are the proof that a prediction or a price came before kickoff. That
only holds if old lines stay as they were, so each version of a file must begin
with the whole previous version.

A pick in `data/bet_ledger.jsonl` is settled in place, so there a line may gain
its result, once. Everything written when it was picked must stay.

CI runs the first form, which also catches a direct push to `main`. It can't undo
one: it turns red, and the commit is named here.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

FOLDER = "data/live"
LEDGER = "data/bet_ledger.jsonl"

#: What settling a pick fills in.
SETTLEMENT = {
    "odds_closing", "closing_price_source", "closing_captured_at", "result", "clv_pct",
    "clv_prob", "profit",
}
#: What settling a row older than these fields adds to it.
ADDED = {"evidence": "legacy", "shown": None}

#: commit -> why its change to old lines was accepted. Without this, one repaired
#: mistake would keep CI red for good. Adding to it needs Gabox's yes.
ACCEPTED: dict[str, str] = {
    "26149bf87dd5c6450d5c6f98ac8ca308087c5fdc": (
        "corrected the price source of all 59 old picks, before this check existed"
    ),
}


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE
    ).stdout


def only_added(old: bytes, new: bytes) -> bool:
    """Whether `new` is `old` plus whole lines."""
    return new.startswith(old) and (not old or old.endswith(b"\n") or new == old)


def only_settled(old: bytes, new: bytes) -> bool:
    """Whether `new` is the ledger `old` with results filled in and picks added."""
    before, after = old.decode().splitlines(), new.decode().splitlines()
    return len(after) >= len(before) and all(
        a == b or _settles(json.loads(a), json.loads(b))
        for a, b in zip(before, after, strict=False)
    )


def _settles(old: dict, new: dict) -> bool:
    if old.get("result") is not None or new.get("result") is None:
        return False
    # Compared as text, because a missing price is NaN and NaN != NaN.
    changed = {
        key for key in old.keys() | new.keys()
        if key not in old or key not in new or json.dumps(old[key]) != json.dumps(new[key])
    }
    return all(
        old.get(key) is None if key in SETTLEMENT
        else key in ADDED and key not in old and new[key] == ADDED[key]
        for key in changed
    )


def allowed(name: str, old: bytes, new: bytes) -> bool:
    return only_settled(old, new) if name == LEDGER else only_added(old, new)


def history_problems(repo: Path) -> list[str]:
    """Every commit on the main line that did more than add lines.

    A merge is compared with the main line before it, so a branch is judged by
    what it brings in, not by the commits it was made of.
    """
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        raise SystemExit("this checkout has no history to check; fetch it with depth 0")
    # -z because git quotes file names with accents otherwise.
    fields = _git(
        repo, "log", "--first-parent", "-m", "--raw", "--no-renames", "--no-abbrev",
        "-z", "--format=commit %H", "HEAD", "--", FOLDER, LEDGER,
    ).decode().split("\0")
    problems = []
    commit = ""
    position = 0
    while position < len(fields):
        field = fields[position].strip("\n")
        position += 1
        if field.startswith("commit "):
            commit = field.removeprefix("commit ")
        elif field.startswith(":"):
            _, _, old, new, status = field.split(" ")
            name = fields[position]
            position += 1
            if status == "A" or commit in ACCEPTED:
                continue
            if status == "D":
                problems.append(f"{commit[:10]} removed {name}")
            elif not allowed(
                name, _git(repo, "cat-file", "blob", old), _git(repo, "cat-file", "blob", new)
            ):
                problems.append(f"{commit[:10]} changed old lines in {name}")
    return problems


def uncommitted_problems(repo: Path) -> list[str]:
    """The same question for the files on disk, compared with HEAD."""
    problems = []
    names = _git(repo, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", FOLDER, LEDGER)
    for name in filter(None, names.decode().split("\0")):
        path = repo / name
        if not path.exists():
            problems.append(f"{name} would be removed")
        elif not allowed(name, _git(repo, "cat-file", "blob", f"HEAD:{name}"), path.read_bytes()):
            problems.append(f"old lines in {name} would change")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncommitted", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)

    problems = (uncommitted_problems if args.uncommitted else history_problems)(args.repo)
    for problem in problems:
        print(f"::error::{problem}")
    if not problems:
        print(f"{FOLDER}: lines were only added. {LEDGER}: picks were only added or settled")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
