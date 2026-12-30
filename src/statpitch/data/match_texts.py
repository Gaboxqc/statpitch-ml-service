"""The written explanations: what the AI model wrote, and what a reader gets (R6).

Our chances change when new results arrive, so a text that was right yesterday can be
wrong today. `shown` therefore checks a saved text against the facts of this moment,
every time, and falls back to the template. Nothing depends on what the check said when
the text was written.

Each text is one line in a monthly file, rejected ones too, and lines are only added.
The API reads this module, so it imports nothing the deployed image lacks.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from statpitch import paths
from statpitch.data import performance
from statpitch.models import explanation
from statpitch.models.match_facts import MatchFacts, match_facts

Source = Literal["llm", "template"]

#: A rejected text is kept to see what went wrong. More than this shows nothing new.
MAX_SAVED = 1000


def facts_by_match(
    predictions: pd.DataFrame,
    reasons: Mapping[str, Mapping[str, float]],
    fixtures: pd.DataFrame,
) -> dict[str, MatchFacts]:
    """The facts of every match whose reasons are known.

    `reasons` has one signed number per signal, positive for the home club. A match
    without them gets no text: a template without a reason would explain nothing.
    """
    neutral = {
        str(fixture_id)
        for fixture_id, is_neutral in zip(
            fixtures["fixture_id"], fixtures["neutral_venue"], strict=True
        )
        if is_neutral
    }
    found = {}
    for row in predictions.to_dict("records"):
        fixture_id = str(row["fixture_id"])
        if fixture_id in reasons:
            found[fixture_id] = match_facts(
                row, reasons[fixture_id], neutral_venue=fixture_id in neutral
            )
    return found


def load_reasons(processed: Path) -> dict[str, dict[str, float]]:
    """fixture_id -> signal -> number, from the file written with the predictions."""
    path = processed / "reasons.parquet"
    if not path.exists():
        return {}
    found: dict[str, dict[str, float]] = {}
    for row in pd.read_parquet(path).itertuples():
        found.setdefault(str(row.fixture_id), {})[str(row.signal)] = float(row.value)
    return found


def load(directory: Path | None = None) -> dict[str, list[dict]]:
    """fixture_id -> everything written about that match, oldest first."""
    found: dict[str, list[dict]] = {}
    for record in performance.read(directory or paths.explanations_dir()):
        found.setdefault(str(record["fixture_id"]), []).append(record)
    return found


def right_now(facts: MatchFacts, written: Iterable[Mapping[str, Any]]) -> str | None:
    """The newest text by the AI model that agrees with the facts, if there is one."""
    for record in reversed(list(written)):
        text = str(record["text"])
        if not explanation.problems(text, facts):
            return text.strip()
    return None


def shown(facts: MatchFacts, written: Iterable[Mapping[str, Any]]) -> tuple[str, Source]:
    text = right_now(facts, written)
    return (text, "llm") if text is not None else (explanation.template(facts), "template")


def to_record(
    facts: MatchFacts, text: str, *, question_id: str, writer: str, model_version: str,
    now: datetime,
) -> dict:
    """The line to save. `rejected` says why the text can't be shown, or is null."""
    problems = explanation.problems(text, facts)
    return {
        "fixture_id": facts.fixture_id,
        "model_version": model_version,
        "written_at": now.isoformat(timespec="seconds"),
        "writer": writer,
        "question_id": question_id,
        "text": text[:MAX_SAVED],
        "rejected": "; ".join(problems)[:MAX_SAVED] or None,
    }


def append(records: list[dict], now: datetime, directory: Path | None = None) -> Path:
    path = (directory or paths.explanations_dir()) / f"{now:%Y-%m}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path
