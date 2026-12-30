"""Let the AI model explain the coming matches, in three steps.

    python scripts/write_explanations.py questions FILE   # what has to be written
    python scripts/write_explanations.py answers FILE OUT # ask the model, needs its server
    python scripts/write_explanations.py save OUT         # check the texts and keep them

Three steps because the middle one runs a program and a model from outside. In
write-explanations.yml it has no access to the repository, and `save` runs in another
job, which trusts nothing it is handed.

A match is asked about when no saved text agrees with its facts any more. So running it
twice writes nothing the second time.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from statpitch import paths
from statpitch.data import match_texts
from statpitch.models import ai_writer
from statpitch.models.match_facts import MatchFacts

log = logging.getLogger("write_explanations")

#: Today and this many days after it. The website shows tomorrow at the latest; one
#: more day means that a late or failed run leaves no gap.
DAYS_AHEAD = 2

#: The checker rejects about one right text in a hundred. More than half means that
#: something changed, such as the wording of the facts.
MANY = 10
TOO_MANY_REJECTED = 0.5

#: The server is gone, so the remaining questions would only wait for nothing.
GIVE_UP_AFTER = 3


def _coming(now: datetime) -> tuple[dict[str, MatchFacts], dict[str, str]]:
    """The facts of the matches to explain, soonest first, and their model versions."""
    processed = paths.processed_dir()
    predictions = pd.read_parquet(processed / "predictions.parquet")
    days = pd.to_datetime(predictions["date"]).dt.date
    soon = predictions[
        (days >= now.date()) & (days <= now.date() + timedelta(days=DAYS_AHEAD))
    ].sort_values(["date", "fixture_id"])
    reasons = match_texts.load_reasons(processed)
    facts = match_texts.facts_by_match(soon, reasons, pd.read_parquet(paths.fixtures_file()))
    if len(facts) < len(soon):
        log.warning("%d coming match(es) have no reasons, so no text", len(soon) - len(facts))
    versions = dict(zip(soon["fixture_id"].astype(str), soon["model_version"], strict=True))
    return facts, versions


def questions(now: datetime) -> list[dict]:
    """One per match without a right text that wasn't answered wrongly before."""
    facts, _ = _coming(now)
    written = match_texts.load()
    found = []
    for fixture_id, match in facts.items():
        records = written.get(fixture_id, [])
        question_id = ai_writer.question_id(match)
        if match_texts.right_now(match, records) is not None:
            continue
        if any(record["question_id"] == question_id for record in records):
            continue
        found.append({
            "fixture_id": fixture_id, "question_id": question_id,
            "messages": ai_writer.messages(match),
        })
    log.info("%d match(es) coming, %d to write about", len(facts), len(found))
    return found


def answers(asked: list[dict], out: Path, address: str) -> int:
    """Ask one by one and keep each answer at once. Returns how many failed."""
    failed = in_a_row = 0
    with out.open("w", encoding="utf-8") as file:
        for number, question in enumerate(asked):
            try:
                text = ai_writer.ask(address, question["messages"])
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                log.error("%s: %s", question["fixture_id"], error)
                failed += 1
                in_a_row += 1
                if in_a_row == GIVE_UP_AFTER:
                    log.error("the AI model doesn't answer; giving up")
                    return failed + len(asked) - number - 1
                continue
            in_a_row = 0
            file.write(json.dumps({
                "fixture_id": question["fixture_id"],
                "question_id": question["question_id"], "text": text,
            }, ensure_ascii=False) + "\n")
            file.flush()
    return failed


def to_save(lines: list[str], now: datetime) -> list[dict]:
    """The records for these answers. An answer to an outdated question is dropped."""
    facts, versions = _coming(now)
    records: dict[str, dict] = {}
    for line in lines:
        answer = json.loads(line)
        fixture_id, text = str(answer["fixture_id"]), str(answer["text"])
        match = facts.get(fixture_id)
        # The predictions can have been updated while the model was writing.
        if match is None or answer["question_id"] != ai_writer.question_id(match):
            log.info("%s: the facts have changed since; the next run asks again", fixture_id)
            continue
        records[fixture_id] = match_texts.to_record(
            match, text, question_id=answer["question_id"], writer=ai_writer.WRITER,
            model_version=str(versions[fixture_id]), now=now,
        )
    return list(records.values())


def too_many_rejected(records: list[dict]) -> bool:
    rejected = sum(record["rejected"] is not None for record in records)
    return len(records) >= MANY and rejected > TOO_MANY_REJECTED * len(records)


def _report(records: list[dict]) -> None:
    """The texts, for reading a sample without opening the data."""
    rejected = [r for r in records if r["rejected"]]
    lines = [f"{len(records)} texts written, {len(rejected)} rejected.", ""]
    lines += [
        f"- {_quoted(r['fixture_id'])}: "
        + (f"**rejected**, {_quoted(r['rejected'])}: " if r["rejected"] else "")
        + _quoted(r["text"])
        for r in rejected + [r for r in records if not r["rejected"]]
    ]
    log.info(lines[0])
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")


def _quoted(text: str) -> str:
    """The AI model's words as code, so that they can't format or link anything."""
    return "`" + re.sub(r"[\s`]+", " ", text).strip() + "`"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("questions")
    step.add_argument("out", type=Path)
    step = steps.add_parser("answers")
    step.add_argument("questions", type=Path)
    step.add_argument("out", type=Path)
    step.add_argument("--address", default="http://127.0.0.1:8080")
    step = steps.add_parser("save")
    step.add_argument("answers", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    now = datetime.now(UTC)

    if args.step == "questions":
        found = questions(now)
        args.out.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
        if output := os.environ.get("GITHUB_OUTPUT"):
            with open(output, "a", encoding="utf-8") as file:
                file.write(f"count={len(found)}\n")
        return 0

    if args.step == "answers":
        failed = answers(
            json.loads(args.questions.read_text(encoding="utf-8")), args.out, args.address
        )
        if failed:
            log.error("%d question(s) got no answer; those matches show the template", failed)
        return 1 if failed else 0

    # Not splitlines(), which also breaks a line at characters JSON leaves as they are.
    lines = args.answers.read_text(encoding="utf-8").split("\n")
    records = to_save([line for line in lines if line], now)
    if records:
        match_texts.append(records, now)
    _report(records)
    if too_many_rejected(records):
        log.error("the checker rejected most texts; look at them in this run's summary")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
