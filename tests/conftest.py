"""Shared fixtures."""

from __future__ import annotations

import pytest

from statpitch import paths


@pytest.fixture(scope="session", autouse=True)
def _ledger_of_its_own(tmp_path_factory):
    """Keep the suite off the committed bet ledger.

    The job tests run the real jobs, and since settlement started working one of
    them rewrote `data/bet_ledger.jsonl` on every run. It also lets the tests of
    an empty ledger mean that, rather than "until the first bet settles".
    """
    path = tmp_path_factory.mktemp("ledger") / "bet_ledger.jsonl"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "bet_ledger_file", lambda: path)
        yield
