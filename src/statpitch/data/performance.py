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
from statpitch.decision.clv_tracker import Evidence, LedgerEntry

#: Matches with closing odds before the gap is worth reading. In the 2024/25 test
#: the model trailed the market by 0.01153, with a standard error of 0.002355 over
#: 2,692 matches (data/final_test_2024_2025.json). With that spread, a gap of that
#: size equals its margin of error, two standard errors, at 450 matches.
MINIMUM_MATCHES = 450

#: Settled picks before their gain is worth reading. On 2019-2024 a gain of 0.5%
#: equals its margin of error at about 910 picks, rounded up here.
MINIMUM_PICKS = 1000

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


# --- betting picks ------------------------------------------------------------

def _gain_margin(settled: Sequence[tuple[str, float]]) -> float | None:
    """Two standard errors of the average gain, given (fixture, gain) pairs.

    Two picks on one match move together, so matches are the independent unit.
    Counting such picks as separate evidence would make the margin too small.
    """
    average = fmean(gain for _, gain in settled) if settled else 0.0
    by_match: dict[str, float] = defaultdict(float)
    for fixture, gain in settled:
        by_match[fixture] += gain - average
    matches = len(by_match)
    if matches < 2:
        return None
    spread = sum(total * total for total in by_match.values()) * matches / (matches - 1)
    return round(2 * math.sqrt(spread) / len(settled), DECIMALS)


def pick_totals(entries: Iterable[LedgerEntry]) -> dict[str, Any]:
    """How picks of ONE label did. The caller must never mix labels."""
    entries = list(entries)
    if len({e.evidence for e in entries}) > 1:
        raise ValueError("Proven and Experimental picks must not be added together")
    settled = [
        (e.fixture_id, gain, profit) for e in entries
        if (gain := e.gain) is not None and (profit := e.unit_profit) is not None
    ]
    profits = [profit for _, _, profit in settled]
    return {
        "picks": len(entries),
        "settled": len(settled),
        # Finished, but no price was saved near kickoff, so they are in no average.
        "without_closing_price": sum(e.is_settled and e.gain is None for e in entries),
        "average_gain": _mean([gain for _, gain, _ in settled]),
        "gain_margin": _gain_margin([(fixture, gain) for fixture, gain, _ in settled]),
        "profit_units": round(sum(profits), DECIMALS) if profits else None,
        "average_return": _mean(profits),
        "minimum_reached": len(settled) >= MINIMUM_PICKS,
    }


def picks_summary(
    entries: Iterable[LedgerEntry], competition_id: str | None = None
) -> dict[str, Any]:
    """Proven and Experimental side by side. There is no total of the two."""
    labels = (Evidence.PROVEN, Evidence.EXPERIMENTAL)
    groups: dict[tuple[str, str], list[LedgerEntry]] = defaultdict(list)
    for entry in entries:
        if entry.evidence in labels and competition_id in (None, entry.competition_id):
            groups[(entry.competition_id, entry.evidence)].append(entry)
    return {
        "minimum_picks": MINIMUM_PICKS,
        **{
            str(label): pick_totals(
                e for (_, evidence), group in groups.items() if evidence == label for e in group
            )
            for label in labels
        },
        "by_competition": [
            {"competition_id": competition, "evidence": evidence, **pick_totals(group)}
            for (competition, evidence), group in sorted(groups.items())
        ],
    }
