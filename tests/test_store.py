"""Archive plus season file (`data.store`)."""

from __future__ import annotations

import pandas as pd
import pytest

from statpitch.data import store


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    (tmp_path / "processed").mkdir()
    _frame("2025-2026", 3).to_parquet(store.archive_file("matches"))
    return tmp_path


def _frame(season, n, competition="ENG.PL"):
    return pd.DataFrame(
        {
            "match_id": [f"{competition}|{season}|{i}" for i in range(n)],
            "competition_id": competition,
            "season": season,
        }
    )


def test_the_season_file_adds_to_the_archive(data):
    assert store.write_season("matches", _frame("2026-2027", 2), 2026) == 2
    assert len(store.load("matches")) == 5


def test_the_season_file_wins_for_a_season_both_hold(data):
    store.write_season("matches", _frame("2025-2026", 4), 2025)
    assert len(store.load("matches")) == 4


def test_a_second_refresh_reports_only_what_is_new(data):
    store.write_season("matches", _frame("2026-2027", 2), 2026)
    assert store.write_season("matches", _frame("2026-2027", 5), 2026) == 3


def test_a_truncated_download_cannot_delete_results(data):
    store.write_season("matches", _frame("2026-2027", 8), 2026)
    with pytest.raises(store.ShrinkageError):
        store.write_season("matches", _frame("2026-2027", 3), 2026)
    assert len(store.load("matches")) == 11


def test_a_missing_competition_counts_as_shrinkage(data):
    both = pd.concat([_frame("2026-2027", 4), _frame("2026-2027", 4, "ITA.SERIEA")])
    store.write_season("matches", both, 2026)
    with pytest.raises(store.ShrinkageError):
        store.write_season("matches", _frame("2026-2027", 5), 2026)


def test_a_new_season_leaves_the_one_before_it_alone(data):
    store.write_season("matches", _frame("2026-2027", 8), 2026)
    assert store.write_season("matches", _frame("2027-2028", 1), 2027) == 1
    assert store.load("matches")["season"].value_counts().to_dict() == {
        "2025-2026": 3, "2026-2027": 8, "2027-2028": 1,
    }


def test_no_tables_is_an_empty_frame(tmp_path, monkeypatch):
    monkeypatch.setenv("STATPITCH_DATA", str(tmp_path))
    assert store.load("cups").empty
