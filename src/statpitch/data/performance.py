"""How the saved predictions have done so far, in totals (R2).

Apart from `scores`, which writes the lines, because the API reads them: `scores`
imports the download code, and the deployed API doesn't install what that needs.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from statpitch import paths

#: Matches with closing odds before the gap is worth reading. In the 2024/25 test
#: the model trailed the market by 0.01153, with a standard error of 0.002355 over
#: 2,692 matches (data/final_test_2024_2025.json). With that spread, a gap of that
#: size equals its margin of error, two standard errors, at 450 matches.
MINIMUM_MATCHES = 450

DECIMALS = 6


def read(directory: Path) -> list[dict]:
    """Every line of the monthly files, oldest first, corrected ones included."""
    records: list[dict] = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            records.extend(json.loads(line) for line in lines if line.strip())
    return records


def current(records: Iterable[dict]) -> list[dict]:
    """The one score of each match that counts. Totals must start from this."""
    latest = {r["fixture_id"]: r for r in records}
    return [r for r in latest.values() if not r.get("withdrawn")]


def _mean(values: Sequence[float]) -> float | None:
    return round(fmean(values), DECIMALS) if values else None


def totals(scored: Iterable[dict]) -> dict[str, Any]:
    """Average marks of the model, and of the closing odds where there are any.

    The gap compares the two on the same matches. `log_loss` covers every match,
    so subtracting `market_log_loss` from it can give a different number.
    """
    scored = list(scored)
    priced = [r for r in scored if r["market_log_loss"] is not None]
    gaps = [r["log_loss"] - r["market_log_loss"] for r in priced]
    return {
        "matches": len(scored),
        "log_loss": _mean([r["log_loss"] for r in scored]),
        "brier": _mean([r["brier"] for r in scored]),
        "matches_with_odds": len(priced),
        "market_log_loss": _mean([r["market_log_loss"] for r in priced]),
        "gap": _mean(gaps),
        # One match has no spread, so its margin is unknown rather than zero.
        "gap_margin": (
            round(2 * stdev(gaps) / math.sqrt(len(gaps)), DECIMALS) if len(gaps) > 1 else None
        ),
        "minimum_reached": len(priced) >= MINIMUM_MATCHES,
    }


def _totals_by(name: str, scored: list[dict]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in scored:
        groups[record[name]].append(record)
    return [{name: key, **totals(groups[key])} for key in sorted(groups)]


@dataclass(frozen=True)
class TrackRecord:
    """Every score that counts, and every model version that saved a prediction."""

    scored: list[dict]
    versions: frozenset[str]

    @classmethod
    def load(cls) -> TrackRecord:
        record = cls(
            current(read(paths.scores_dir())),
            frozenset(r["model_version"] for r in read(paths.saved_predictions_dir())),
        )
        # A line with a field missing should fail here, not in a request.
        record.summary()
        return record

    def summary(
        self, competition_id: str | None = None, model_version: str | None = None
    ) -> dict[str, Any]:
        scored = [
            r for r in self.scored
            if competition_id in (None, r["competition_id"])
            and model_version in (None, r["model_version"])
        ]
        return {
            "total": totals(scored),
            "by_competition": _totals_by("competition_id", scored),
            "by_model_version": _totals_by("model_version", scored),
        }
