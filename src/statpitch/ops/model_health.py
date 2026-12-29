"""Does the live model still get what it learned from, and does it still work? (R5)

Four checks, answering like those in `ops.health`: a `Problem`, None for healthy, or
no answer when there was too little to judge. They read, and never change the model.

Leagues only. How many inputs of a cup match are blank depends on who was drawn, and
most cup matches have no closing odds to compare with.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean, stdev

import pandas as pd

from statpitch import taxonomy
from statpitch.data import performance, scores
from statpitch.data.identity import ClubIndex
from statpitch.features import pipeline
from statpitch.models import versions
from statpitch.ops.health import ML_REPO, Findings, Problem, quoted

log = logging.getLogger(__name__)

LEAGUES = tuple(
    c.competition_id for c in taxonomy.registry() if c.competition_type == "league"
)


def _name(competition_id: str) -> str:
    return taxonomy.get(competition_id).name


# --- sources ------------------------------------------------------------------

#: A league's latest results, judged together. About two rounds.
RECENT_RESULTS = 20

#: The model relies on a source when at least this share of its training matches had it.
RELIED_ON = 0.9

#: Below this share of `RECENT_RESULTS`, the source has stopped. The lowest healthy
#: share from 2018 to 2025 was 0.70, in Turkey in 2023, when matches were awarded
#: without being played.
STOPPED = 0.5


@dataclass(frozen=True)
class Source:
    name: str
    #: Measured by removing the source for the whole of 2024/25 (task 23).
    means: str
    todo: str


_FOOTBALL_DATA = (
    "They come from football-data.co.uk with the results. Check there whether the columns "
    "are still filled or have a new name."
)

SOURCES = {
    "odds": Source(
        "Closing odds",
        "This is the source the model needs most: a season without it more than doubled the "
        "gap to the closing odds. Accuracy can't be compared with the market either.",
        _FOOTBALL_DATA,
    ),
    "shots": Source(
        "Shots on target",
        "The model works with old shots. Over a whole season that made it slightly worse.",
        _FOOTBALL_DATA,
    ),
    "xg": Source(
        "Expected goals (xG)",
        "The model works with old xG. Over a whole season that made it slightly worse, "
        "or no worse than chance.",
        "Open the last run of [Refresh results]"
        f"(https://github.com/{ML_REPO}/actions/workflows/refresh-results.yml) and look for "
        "\"understat\". Either `data/understat.py` needs a fix, or the model should stop "
        "using xG.",
    ),
}


def matches_with(
    matches: pd.DataFrame, odds: pd.DataFrame, xg: pd.DataFrame
) -> dict[str, set[str]]:
    """The matches each source has something for."""
    shots = matches["home_shots_target"].notna() & matches["away_shots_target"].notna()
    return {
        "odds": set(scores.closing_prices(odds)),
        "shots": set(matches.loc[shots, "match_id"]),
        "xg": set() if xg.empty else set(
            xg.loc[xg["home_xg"].notna() & xg["away_xg"].notna(), "match_id"]
        ),
    }


def check_sources(
    matches: pd.DataFrame, held: dict[str, set[str]], learned_from: Collection[str]
) -> Findings:
    """Has a source stopped that the model learned from?

    The model's inputs can't show it. Form and ratings keep their last values, so an
    input stays filled for months after its source has stopped.
    """
    finished = matches[matches["home_goals"].notna()].sort_values("date", kind="stable")
    learned = finished["season"].isin(learned_from)
    findings: Findings = {}
    for key, source in SOURCES.items():
        filled = finished["match_id"].isin(held[key])
        stopped = []
        for competition_id, league in finished.groupby("competition_id"):
            had = filled[league.index]
            in_training = had[learned[league.index]]
            if in_training.empty or in_training.mean() < RELIED_ON:
                continue
            recent = had.tail(RECENT_RESULTS)
            if recent.mean() < STOPPED:
                stopped.append(f"{_name(str(competition_id))} ({recent.sum()} of {len(recent)})")
        findings[f"source-{key}"] = Problem(
            title=f"{source.name} stopped arriving",
            happened="Latest results that have them: " + ", ".join(stopped) + ".",
            means=source.means,
            todo=source.todo,
        ) if stopped else None
    return findings


# --- clubs --------------------------------------------------------------------

#: Results a league needs before each of its clubs should have one. About three rounds.
SETTLED_IN = 30


def check_clubs(
    upcoming: pd.DataFrame, matches: pd.DataFrame, index: ClubIndex
) -> Findings:
    """Is there a club with matches to come and no result this season?

    Then its name in the fixture list was not matched with its name in the results,
    and the model treats it as a club without a past. One such club is too few to be
    noticed by `check_inputs`.
    """
    coming = upcoming[upcoming["competition_id"].isin(LEAGUES)]
    if coming.empty:
        return {}
    finished = matches[
        matches["home_goals"].notna() & matches["season"].isin(set(coming["season"]))
    ]
    played = index.apply(finished[["competition_id", "season", "home_team", "away_team"]])
    unknown = []
    for key, listed in coming.groupby(["competition_id", "season"]):
        done = played[(played["competition_id"] == key[0]) & (played["season"] == key[1])]
        if len(done) >= SETTLED_IN:
            strangers = _clubs(listed) - _clubs(done)
            unknown += [f"{_name(key[0])}: {quoted(club)}" for club in sorted(strangers)]
    if not unknown:
        return {"unknown-club": None}
    return {"unknown-club": Problem(
        title="A league club isn't recognised",
        happened="These clubs have matches to come, and no result this season:\n"
        + "\n".join(f"- {club}" for club in unknown),
        means="Their matches are predicted without any history, so those predictions are poor.",
        todo=(
            "Find the club's name in the results, and add the name above to `EXTRA_ALIASES` "
            "in `data/identity.py`."
        ),
    )}


def _clubs(rows: pd.DataFrame) -> set[str]:
    return set(rows["home_team"]) | set(rows["away_team"])


# --- inputs -------------------------------------------------------------------

#: Fewer coming matches than this say little: one blank among the last five of a
#: season is 20%.
MIN_COMING = 20


def check_inputs(
    history: pd.DataFrame, upcoming: pd.DataFrame, columns: Sequence[str]
) -> Findings:
    """Are the model's inputs emptier for the coming matches than in training?"""
    coming = upcoming[upcoming["competition_id"].isin(LEAGUES)]
    counts = coming["competition_id"].value_counts()
    coming = coming[coming["competition_id"].isin(counts[counts >= MIN_COMING].index)]
    if coming.empty:
        return {}
    by_league: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for key, gap in pipeline.coverage_gap(history, coming, list(columns)).items():
        competition_id, column = key.split(":")
        by_league[competition_id].append((gap, column))
    if not by_league:
        return {"blank-inputs": None}
    lines = []
    for competition_id, gaps in by_league.items():
        gap, column = max(gaps)
        lines.append(
            f"- {_name(competition_id)}: {len(gaps)} of {len(columns)} inputs. The worst is "
            f"`{column}`, blank on {gap:.0%} more matches than in training"
        )
    return {"blank-inputs": Problem(
        title="The model's inputs are blank",
        happened="Coming matches miss inputs that the model learned from:\n" + "\n".join(lines),
        means="These predictions are poor. With every input blank they are hardly better than "
              "always giving the average result.",
        todo=(
            "The usual cause is club names that no longer match. Compare the names in "
            "`fixtures.parquet` with those in the results, and see `data/identity.py`."
        ),
    )}


# --- accuracy -----------------------------------------------------------------

#: The latest scored matches, judged together.
WINDOW = 400

#: Fewer than this are not judged. Starting here finds a broken model 300 matches
#: sooner than waiting for a full window, with hardly more false alarms (8.5% of
#: simulated healthy seasons, against 7.8%).
MIN_SCORED = 100

#: How far above the normal gap an issue opens, and below which it closes, in
#: standard errors. In between it stays as it is: with one line for both, a fault
#: near it opened and closed nine times a season.
OPEN_ABOVE = 3.0
CLOSE_BELOW = 2.0


def check_accuracy(scored: Iterable[dict], normal_gap: float) -> Findings:
    """Is the gap to the closing odds larger than in training, by more than chance?

    `scored` is every score that counts, `normal_gap` the one measured when the live
    model was trained. It finds a broken model within weeks. It can't see a small
    decline: a gap that doubles takes about 800 matches to stand out.
    """
    # Cups are compared with prices we saved ourselves, and have another normal gap.
    league = sorted(
        (r for r in scored if r["closing_source"] == scores.CLOSING_SOURCE),
        key=lambda r: (r["kickoff_utc"], r["fixture_id"]),
    )
    recent = league[-WINDOW:]
    if len(recent) < MIN_SCORED:
        log.info("accuracy is not judged yet: %d of %d matches", len(recent), MIN_SCORED)
        return {}
    gaps = [r["log_loss"] - r["market_log_loss"] for r in recent]
    gap, error = fmean(gaps), stdev(gaps) / math.sqrt(len(gaps))
    excess = gap - normal_gap
    log.info(
        "accuracy: gap %.4f over %d matches, normally %.4f, standard error %.4f",
        gap, len(recent), normal_gap, error,
    )
    if excess <= CLOSE_BELOW * error:
        return {"accuracy": None}
    if excess <= OPEN_ABOVE * error:
        return {}
    return {"accuracy": Problem(
        title="The model is less accurate than it should be",
        happened=(
            f"Over the last {len(recent)} league matches, its log loss was {gap:.4f} worse than "
            f"the closing odds. In training that was {normal_gap:.4f}. Chance explains a "
            f"difference of about {CLOSE_BELOW * error:.4f}, and this one is {excess:.4f}.\n\n"
            + _table("League", "competition_id", recent)
            + "\n\n" + _table("Model version", "model_version", recent)
        ),
        means="Something is probably broken: the predictions are worse than bad luck explains.",
        todo=(
            "Look at the other open issues first, because a missing source is the usual cause. "
            "If there is none, see whether one league or one model version stands out. "
            "An older version can be made live with [Promote a model]"
            f"(https://github.com/{ML_REPO}/actions/workflows/promote-model.yml)."
        ),
    )}


def _table(heading: str, field: str, scored: list[dict]) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in scored:
        groups[_name(record[field]) if field == "competition_id" else record[field]].append(record)
    rows = [
        f"| {name} | {len(group)} | {performance.totals(group)['gap']:+.4f} |"
        for name, group in sorted(groups.items())
    ]
    return "\n".join([f"| {heading} | Matches | Gap |", "|---|---|---|", *rows])


# --- together -----------------------------------------------------------------

@dataclass(frozen=True)
class Inputs:
    """What the checks read, so that a planted fault can replace any of it."""

    matches: pd.DataFrame
    odds: pd.DataFrame
    xg: pd.DataFrame
    assembled: pipeline.Assembled
    scored: list[dict]
    record: versions.Entry


def check_model(inputs: Inputs) -> Findings:
    assembled, record = inputs.assembled, inputs.record
    return {
        **check_sources(
            inputs.matches,
            matches_with(inputs.matches, inputs.odds, inputs.xg),
            record.train_seasons[-pipeline.BASELINE_SEASONS:],
        ),
        **check_clubs(assembled.upcoming, inputs.matches, assembled.index),
        **check_inputs(assembled.history, assembled.upcoming, record.feature_columns),
        **check_accuracy(inputs.scored, record.metrics["vs_market"]["all"]["gap"]),
    }
