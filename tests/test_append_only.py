"""The check that nobody edits an old line in `data/live/`."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_append_only", ROOT / "scripts" / "check_append_only.py"
)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

NAME = "data/live/predictions/2027-01.jsonl"


class Repo:
    def __init__(self, path: Path):
        self.path = path
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.path), "-c", "user.name=t", "-c", "user.email=t@example.com",
             "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    def write(self, text: str | None, name: str = NAME) -> None:
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True) if text is None else path.write_text(text, encoding="utf-8")

    def commit(self, text: str | None, name: str = NAME) -> str:
        self.write(text, name)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def run(self, *args: str) -> int:
        return check.main(["--repo", str(self.path), *args])


@pytest.fixture
def repo(tmp_path):
    made = Repo(tmp_path)
    made.commit("a\nb\n")
    return made


def test_added_lines_and_new_files_pass(repo):
    repo.commit("a\nb\nc\n")
    repo.commit("é\n", "data/live/predictions/2027-02 é.jsonl")
    assert repo.run() == 0


BROKEN = {
    "edited": "a\nB\n", "removed line": "a\n", "reordered": "b\na\n",
    "inserted above": "z\na\nb\n", "emptied": "", "removed file": None,
}


@pytest.mark.parametrize("text", BROKEN.values(), ids=BROKEN.keys())
def test_any_other_change_fails_before_and_after_the_commit(repo, text, capsys):
    repo.write(text)
    assert repo.run("--uncommitted") == 1
    commit = repo.commit(text)
    assert repo.run() == 1
    out = capsys.readouterr().out
    assert commit[:10] in out
    assert NAME in out


def test_an_edit_that_was_put_back_still_shows(repo):
    repo.commit("a\nB\n")
    repo.commit("a\nb\n")
    assert repo.run() == 1


def test_a_renamed_file_fails(repo):
    repo.git("mv", NAME, "data/live/predictions/2026-12.jsonl")
    assert repo.run("--uncommitted") == 1
    repo.git("commit", "-q", "-m", "x")
    assert repo.run() == 1


def test_an_unfinished_last_line_cannot_be_continued():
    assert check.only_added(b'{"p": 0.1', b'{"p": 0.1') is True
    assert check.only_added(b'{"p": 0.1', b'{"p": 0.19}\n') is False


def test_a_merge_is_judged_by_what_it_brings_in(repo):
    """A branch that edits an old line fails, however it is merged."""
    repo.git("checkout", "-q", "-b", "side")
    repo.commit("a\nB\n")
    repo.git("checkout", "-q", "main")
    repo.commit("other\n", "README.md")
    repo.git("merge", "-q", "--no-ff", "-m", "merge", "side")
    assert repo.run() == 1


def test_a_branch_behind_main_passes(repo):
    """Its merge with `main` has the new lines on the main side already."""
    repo.git("checkout", "-q", "-b", "side")
    repo.commit("other\n", "README.md")
    repo.git("checkout", "-q", "main")
    repo.commit("a\nb\nc\n")
    repo.git("merge", "-q", "--no-ff", "-m", "merge", "side")
    assert repo.run() == 0


def test_an_accepted_commit_passes(repo, monkeypatch):
    commit = repo.commit("a\nB\n")
    monkeypatch.setitem(check.ACCEPTED, commit, "a reason")
    assert repo.run() == 0


def test_files_outside_the_folder_are_not_checked(repo):
    repo.commit("one\n", "data/other.json")
    repo.commit("two\n", "data/other.json")
    assert repo.run() == 0


def test_a_checkout_without_history_is_an_error_not_a_pass(repo, tmp_path_factory):
    repo.commit("a\nb\nc\n")
    clone = tmp_path_factory.mktemp("clone") / "c"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{repo.path}", str(clone)], check=True
    )
    with pytest.raises(SystemExit, match="no history"):
        check.main(["--repo", str(clone)])


# --- the bet ledger -----------------------------------------------------------

LEDGER = "data/bet_ledger.jsonl"
PICK = {"fixture_id": "a", "odds_taken": 2.0, "result": None, "profit": None}
OLD = json.dumps(PICK)
DONE = json.dumps({**PICK, "result": "won", "profit": 0.0, "evidence": "legacy", "shown": None})
NEW = json.dumps({**PICK, "fixture_id": "b", "evidence": "proven", "shown": True})


def test_picks_can_be_added_and_settled(repo):
    repo.commit(f"{OLD}\n", LEDGER)
    repo.write(f"{DONE}\n{NEW}\n", LEDGER)
    assert repo.run("--uncommitted") == 0
    repo.commit(f"{DONE}\n{NEW}\n", LEDGER)
    assert repo.run() == 0


def test_when_the_closing_price_was_saved_is_part_of_settling(repo):
    """Also on a pick recorded before that field existed, but only once."""
    for pick in (PICK, {**PICK, "closing_captured_at": None}):
        done = {**pick, "result": "won", "profit": 0.0, "closing_captured_at": "19:30"}
        assert check._settles(pick, done)
        assert not check._settles(pick, {**done, "result": None})
        assert not check._settles(done, {**done, "closing_captured_at": "19:45"})


@pytest.mark.parametrize("line", [
    json.dumps({**PICK, "odds_taken": 2.5}),
    json.dumps({**json.loads(DONE), "odds_taken": 2.5}),
    json.dumps({**json.loads(DONE), "evidence": "proven"}),
    json.dumps({**PICK, "evidence": "legacy"}),
    NEW,
], ids=["price", "price while settling", "a better label", "label alone", "another pick"])
def test_a_recorded_pick_cannot_be_edited(repo, line):
    repo.commit(f"{OLD}\n", LEDGER)
    repo.write(f"{line}\n", LEDGER)
    assert repo.run("--uncommitted") == 1
    repo.commit(f"{line}\n", LEDGER)
    assert repo.run() == 1


@pytest.mark.parametrize("text", [
    "", None, json.dumps({**json.loads(DONE), "result": "lost"}) + "\n",
], ids=["row removed", "file removed", "result changed"])
def test_a_settled_pick_is_final(repo, text):
    repo.commit(f"{DONE}\n", LEDGER)
    repo.write(text, LEDGER)
    assert repo.run("--uncommitted") == 1
