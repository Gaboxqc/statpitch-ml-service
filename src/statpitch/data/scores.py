"""Finished matches, scored against what was predicted before kickoff (R2).

Each match gets the log loss and Brier score of its saved prediction, next to the
log loss of the bookmakers' closing odds. One match is one line in a monthly file,
and lines are only ever added, like the predictions themselves. A result that is
corrected later adds a line, and the last line of a match counts:
`performance.current`.

Cup matches are scored on the 90-minute result, as they are predicted. No archive has
their closing odds, so they are compared with the prices we saved near kickoff.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from statpitch import paths
from statpitch.data import closing_odds, performance, saved_predictions
from statpitch.data.football_data_live import SOURCE_TZ
from statpitch.data.identity import ClubIndex
from statpitch.decision.devig import DevigError, Method, devig

log = logging.getLogger(__name__)

OUTCOMES = ("home", "draw", "away")

#: The average closing price over all bookmakers, the benchmark the model's own
#: tests use. The results file has had no Pinnacle price since July 2025.
CLOSING_SOURCE = "football-data average"

#: The same average for a cup, saved by us within 3 hours of kickoff.
OWN_CLOSING_SOURCE = "The Odds API average"

#: A result this late is worth a look: the source is behind, the match was
#: postponed, or a club changed its name.
OVERDUE = timedelta(days=3)

#: How far back to report results that had no prediction, so that one old gap is
#: not repeated in every log for the rest of the season.
REPORT_WINDOW = timedelta(days=14)

_TEAMS = ["competition_id", "season", "home_team", "away_team"]

#: A line is added again only when one of these changed.
_FACTS = ("kickoff_utc", "home_goals", "away_goals", "predicted_at")


@dataclass
class Report:
    """The lines to add, and the matches someone should look at."""

    records: list[dict] = field(default_factory=list)
    #: Finished, but nothing was saved before kickoff.
    unpredicted: list[str] = field(default_factory=list)
    #: Predicted, and over `OVERDUE` past kickoff without a result.
    overdue: list[str] = field(default_factory=list)


def month_file(when: datetime, directory: Path | None = None) -> Path:
    return (directory or paths.scores_dir()) / f"{when:%Y-%m}.jsonl"


def load(directory: Path | None = None) -> list[dict]:
    """Every line, oldest first, corrected ones included."""
    return performance.read(directory or paths.scores_dir())


def append(records: list[dict], now: datetime, directory: Path | None = None) -> Path:
    """Add lines to the month's file. Existing lines are never touched."""
    # allow_nan=False: NaN is not JSON, and would break every later reader.
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    path = month_file(now, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


# --- the two marks ------------------------------------------------------------

def log_loss(probabilities: dict[str, float], result: str) -> float:
    """How surprised the forecast was by what happened. 0 is perfect."""
    # The same floor as `training.match_losses`: a flat 0 would be infinite.
    return -math.log(max(probabilities[result], 1e-15))


def brier(probabilities: dict[str, float], result: str) -> float:
    """Squared distance over the three outcomes: 0 is perfect, 2 is worst."""
    return sum((probabilities[name] - (name == result)) ** 2 for name in OUTCOMES)


def outcome(home_goals: int, away_goals: int) -> str:
    if home_goals == away_goals:
        return "draw"
    return "home" if home_goals > away_goals else "away"


# --- what each match needs ----------------------------------------------------

def published_kickoff(match: dict) -> datetime | None:
    """The kickoff published with the result, or None.

    Cup results carry it in UTC. The league files are in UK time for every league.
    """
    if isinstance(match.get("kickoff_utc"), str):
        return datetime.fromisoformat(match["kickoff_utc"])
    clock = match.get("kickoff_local")
    if clock is None or pd.isna(clock):
        return None
    local = pd.Timestamp(f"{match['date']:%Y-%m-%d} {clock}", tz=SOURCE_TZ)
    return local.tz_convert(UTC).to_pydatetime()


def closing_prices(odds: pd.DataFrame) -> dict[str, list[float]]:
    """match_id -> average closing price of home, draw and away, where all exist."""
    if odds.empty:
        return {}
    close = odds[
        (odds["market"] == "1x2") & (odds["snapshot"] == "close") & odds["odds_avg"].notna()
    ]
    wide = (
        close.drop_duplicates(["match_id", "selection"])
        .pivot(index="match_id", columns="selection", values="odds_avg")
        .reindex(columns=list(OUTCOMES))
        .dropna()
    )
    return {str(row[0]): [float(price) for price in row[1:]] for row in wide.itertuples()}


def _listed(fixtures: pd.DataFrame, fixture_ids: Iterable[str]) -> pd.DataFrame:
    """The clubs we name, from the fixture list and from the predictions.

    Both, because a match leaves the fixture list once it is played, and a
    promoted club's name can only be matched while it is on some list.
    """
    # A cup tie's id has a fifth part, the round.
    parts = [p for f in fixture_ids if len(p := f.split("|")) == len(_TEAMS)]
    saved = pd.DataFrame(parts, columns=_TEAMS)
    if fixtures.empty:
        return saved
    return pd.concat([fixtures[_TEAMS], saved], ignore_index=True)


def _find_results(
    matches: pd.DataFrame, fixtures: pd.DataFrame, fixture_ids: Iterable[str]
) -> tuple[list[dict], dict[str, dict]]:
    """This season's results, and which of them belongs to each fixture_id."""
    listed = _listed(fixtures, fixture_ids)
    if matches.empty or listed.empty:
        return [], {}
    finished = matches[
        matches["season"].isin(set(listed["season"]))
        & matches["home_goals"].notna()
        & matches["away_goals"].notna()
    ]
    index = ClubIndex.load()
    # One season at a time: `learn` reads the season off the first row.
    for _, one_season in listed.groupby("season"):
        index = index.learn(finished, one_season)
    results = index.apply(finished).to_dict("records")
    by_teams = {tuple(match[name] for name in _TEAMS): match for match in results}
    found = {}
    for fixture_id in fixture_ids:
        parts = fixture_id.split("|")
        if len(parts) != len(_TEAMS):
            continue
        competition_id, season, home, away = parts
        match = by_teams.get((
            competition_id, season, index.canonical(home, season), index.canonical(away, season)
        ))
        if match is not None:
            found[fixture_id] = match
    return results, found


def cup_results(cups: pd.DataFrame) -> dict[str, dict]:
    """fixture_id -> result. Only ESPN's results carry the id we predicted under."""
    if "fixture_id" not in cups.columns:
        return {}
    finished = cups[cups["fixture_id"].notna() & cups["home_goals"].notna()]
    return {str(match["fixture_id"]): match for match in finished.to_dict("records")}


# --- scoring ------------------------------------------------------------------

def _score(
    prediction: dict,
    match: dict,
    kickoff: datetime,
    prices: list[float] | None,
    source: str,
    method: Method,
    now: datetime,
) -> dict:
    home_goals, away_goals = int(match["home_goals"]), int(match["away_goals"])
    result = outcome(home_goals, away_goals)
    model = {name: float(prediction[f"prob_{name}"]) for name in OUTCOMES}
    market = None
    if prices is not None:
        try:
            fair = devig(prices, method).probabilities
        except DevigError as exc:
            log.warning("%s: closing odds not used: %s", prediction["fixture_id"], exc)
        else:
            market = {name: float(p) for name, p in zip(OUTCOMES, fair, strict=True)}
    return {
        "fixture_id": prediction["fixture_id"],
        "competition_id": prediction["competition_id"],
        "kickoff_utc": kickoff.isoformat(timespec="seconds"),
        "model_version": prediction["model_version"],
        "predicted_at": prediction["saved_at"],
        "scored_at": now.isoformat(timespec="seconds"),
        "home_goals": home_goals,
        "away_goals": away_goals,
        "result": result,
        "log_loss": round(log_loss(model, result), 6),
        "brier": round(brier(model, result), 6),
        **{f"closing_{name}": market and round(market[name], 6) for name in OUTCOMES},
        "closing_source": source if market else None,
        "devig_method": method if market else None,
        "market_log_loss": round(log_loss(market, result), 6) if market else None,
    }


def _is_news(record: dict, previous: dict | None) -> bool:
    if previous is None or any(record[name] != previous.get(name) for name in _FACTS):
        return True
    # A price that arrives late is added. One that is merely revised is not, or
    # the source rounding a number differently would restate the whole season.
    return previous["market_log_loss"] is None and record["market_log_loss"] is not None


def score_finished(
    predictions: Iterable[dict],
    matches: pd.DataFrame,
    odds: pd.DataFrame,
    fixtures: pd.DataFrame,
    scored: Iterable[dict],
    method_for: Callable[[str], Method],
    now: datetime,
    cups: pd.DataFrame | None = None,
    own_prices: Iterable[dict] = (),
) -> Report:
    """Score every finished match that has news since its last line.

    `own_prices` are the records of `closing_odds`, for the cups.
    """
    own_prices = list(own_prices)
    saved: dict[str, list[dict]] = defaultdict(list)
    for line in predictions:
        saved[line["fixture_id"]].append(line)
    report = Report()
    if not saved:
        return report

    latest = {line["fixture_id"]: line for line in scored}
    results, found = _find_results(matches, fixtures, list(saved))
    if cups is not None:
        ties = cup_results(cups)
        results = [*results, *ties.values()]
        found.update({fixture_id: ties[fixture_id] for fixture_id in saved if fixture_id in ties})
    wanted = {match["match_id"] for match in found.values()}
    prices = closing_prices(odds if odds.empty else odds[odds["match_id"].isin(wanted)])
    counted_matches = set()

    for fixture_id, lines in saved.items():
        known = [r["kickoff_utc"] for r in lines if r["kickoff_utc"]]
        kickoff = datetime.fromisoformat(known[-1]) if known else None
        match = found.get(fixture_id)
        if match is None:
            if kickoff is not None and now - kickoff > OVERDUE:
                report.overdue.append(fixture_id)
            continue
        kickoff = published_kickoff(match) or kickoff
        prediction = saved_predictions.counted(lines, kickoff)
        previous = latest.get(fixture_id)
        if prediction is None or kickoff is None:
            if previous and not previous.get("withdrawn"):
                # The kickoff was corrected to before the prediction. The old
                # line can't be edited, so this one takes the score back.
                report.records.append({
                    "fixture_id": fixture_id,
                    "competition_id": previous["competition_id"],
                    "scored_at": now.isoformat(timespec="seconds"),
                    "withdrawn": True,
                })
            continue
        counted_matches.add(match["match_id"])
        closing, source = prices.get(match["match_id"]), CLOSING_SOURCE
        if prediction["competition_id"] in closing_odds.CUPS:
            own = closing_odds.closing_price(own_prices, fixture_id, kickoff)
            closing = [float(own["average"][name]) for name in OUTCOMES] if own else None
            source = OWN_CLOSING_SOURCE
        record = _score(
            prediction, match, kickoff, closing, source,
            method_for(prediction["competition_id"]), now,
        )
        if _is_news(record, previous):
            report.records.append(record)

    started = min(datetime.fromisoformat(r["saved_at"]) for lines in saved.values() for r in lines)
    since = max(started, now - REPORT_WINDOW)
    for match in results:
        kickoff = published_kickoff(match)
        if match["match_id"] not in counted_matches and kickoff is not None and kickoff > since:
            report.unpredicted.append(str(match["match_id"]))
    return report
