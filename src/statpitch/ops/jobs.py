"""Scheduled jobs: flag the card, settle the ledger (Design §10).

These live here rather than as shell in a workflow file because they carry real
correctness requirements and a YAML step cannot be unit-tested. The workflows in
`.github/workflows/` are thin: check out, install, call one of these, commit.

Three properties, each of which has a way of going wrong quietly:

**Idempotent.** A workflow can be re-run by hand, retried by a flaky runner, or
fire twice across a DST boundary. The ledger is append-only, so a second run that
appends the same recommendation again does not overwrite anything — it silently
doubles the exposure and the sample size, which then flows into the CLV
statistics as if it were independent evidence. Both jobs therefore key on what is
already in the ledger and report what they skipped.

**Honest about time.** GitHub's scheduled workflows are best-effort. They are
routinely delayed at peak times, and can be skipped outright. Anything recorded
here uses the ACTUAL run time, never the nominal cron time, because the CLV
measurement is "Friday-to-close" and a snapshot mislabelled by six hours is worse
than a missing one. Delay beyond a threshold is reported rather than swallowed.

**Free of the API budget.** No job here calls API-Football. Live prices come from
football-data.co.uk, which is free and keyless, so nothing on this path spends
the 100/day allowance. Anything that later needs it goes through
`statpitch.quota`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from statpitch import decision_config, paths
from statpitch.data import closing_odds, scores, store
from statpitch.data.identity import ClubIndex
from statpitch.decision import clv_tracker as clv
from statpitch.decision.devig import devig

log = logging.getLogger(__name__)

#: How late a scheduled run may be before the record says so. GitHub Actions
#: delays of a few minutes are routine; half an hour means the snapshot is no
#: longer the thing it is named after.
MAX_SCHEDULE_DELAY = timedelta(minutes=30)


class JobError(RuntimeError):
    pass


@dataclass
class JobResult:
    """What a run did, in a form a workflow can print and a test can assert on."""

    job: str
    ran_at: str
    ok: bool = True
    #: Free-text reason when the job deliberately did nothing.
    reason: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        counts = " ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        parts = [f"[{self.job}] {'ok' if self.ok else 'FAILED'} {counts}".rstrip()]
        if self.reason:
            parts.append(f"  reason: {self.reason}")
        parts.extend(f"  warning: {w}" for w in self.warnings)
        return "\n".join(parts)


def _now(now: datetime | None = None) -> datetime:
    return now or datetime.now(UTC)


def _schedule_warning(ran_at: datetime, scheduled_for: datetime | None) -> str | None:
    """Report a late run rather than pretending it was punctual."""
    if scheduled_for is None:
        return None
    delay = ran_at - scheduled_for
    if delay > MAX_SCHEDULE_DELAY:
        return (
            f"ran {delay} after its {scheduled_for.isoformat()} slot; GitHub "
            "scheduled workflows are best-effort and this one drifted past the "
            f"{MAX_SCHEDULE_DELAY} threshold. Timestamps below are the real ones."
        )
    if delay < -MAX_SCHEDULE_DELAY:
        # The workflow derives its slot as "today at the cron hour", so a run
        # delayed across midnight computes tomorrow's slot and would otherwise
        # report itself as early. A slot in the future means the label is wrong,
        # which is the same problem as a late run and needs the same flag.
        return (
            f"slot {scheduled_for.isoformat()} is {-delay} in the future, so the "
            "nominal time is unreliable — most likely a run delayed across a date "
            "boundary. Timestamps below are the real ones."
        )
    return None


# --- flag_card ----------------------------------------------------------------

def flag_card(
    *,
    now: datetime | None = None,
    scheduled_for: datetime | None = None,
    ledger_path: Path | None = None,
    config=None,
) -> JobResult:
    """Record every pick of today and tomorrow in the ledger (FR-25, FR-29).

    Every pick, not only the ones shown: a record of the best three a day would
    take years to prove anything, and would hide what the rule does as a whole.

    Reads the card `scripts/build_card.py` produced. With the decision config
    unfitted this flags nothing, and that is the correct behaviour rather than a
    stub: `w` fits at 0.000, so there is no measured edge to stake, and
    `StakingEngine` refuses to size from placeholder parameters.

    The job still runs, still records that it ran, and still says why it flagged
    nothing. A scheduled job that silently produces an empty result is
    indistinguishable from one that is broken.

    Until Plan §4 Phase B there was a third possibility this could not report:
    that the machinery had never been connected at all. The fitted branch used to
    return "no fixture source is wired in", which is neither a refusal nor a
    result. It now reads a real card or says the card is missing.
    """
    ran_at = _now(now)
    config = config or decision_config.config()
    result = JobResult(job="flag_card", ran_at=ran_at.isoformat())

    warning = _schedule_warning(ran_at, scheduled_for)
    if warning:
        result.warnings.append(warning)

    if config.is_placeholder:
        result.counts = {"considered": 0, "flagged": 0, "skipped_duplicate": 0}
        result.reason = (
            f"decision_config '{config.config_version}' is unfitted "
            f"(status={config.status}), and the fitted market-shrinkage weight is "
            "0.000 — the model adds nothing over the closing line, so there is "
            "nothing to flag. Staking stays disabled until both change."
        )
        log.info("flag_card: nothing flagged (%s)", result.reason)
        return result

    # The duplicate guard matters because an append-only ledger can't un-append.
    ledger = clv.BetLedger(ledger_path or paths.bet_ledger_file())
    already = _flagged_keys(ledger)

    card_path = paths.card_file()
    if not card_path.exists():
        result.counts = {"considered": 0, "flagged": 0, "skipped_duplicate": len(already)}
        result.reason = (
            f"no card at {card_path.name} — run scripts/build_card.py, which "
            "refresh_fixtures does as its last step."
        )
        return result

    card = pd.read_parquet(card_path)
    picks = card[card["evidence"].notna()] if "evidence" in card else card.iloc[0:0]
    # Tomorrow's too: about one match in seven starts before this job does.
    end = pd.Timestamp(ran_at).tz_convert(None).normalize() + pd.Timedelta(days=2)
    picks = picks[picks["kickoff_utc"].isna() | (picks["kickoff_utc"] < end)]

    counts = {
        "considered": len(picks), "flagged": 0, "shown": 0,
        "skipped_duplicate": 0, "skipped_started": 0, "skipped_old_price": 0,
    }
    for record in picks.to_dict("records"):
        key = (str(record["fixture_id"]), str(record["selection_key"]))
        kickoff = record["kickoff_utc"]
        if key in already:
            counts["skipped_duplicate"] += 1
            continue
        if pd.isna(kickoff) or kickoff.tz_localize(UTC) <= ran_at:
            counts["skipped_started"] += 1
            continue
        if ran_at - _captured_at(record["capture_id"]) > MAX_PRICE_AGE:
            counts["skipped_old_price"] += 1
            continue
        ledger.append(
            clv.flag(
                fixture_id=str(record["fixture_id"]),
                competition_id=str(record["competition_id"]),
                selection=str(record["selection_key"]),
                market_family=str(record["market_family"]),
                odds_taken=float(record["odds_max"]),
                # The price is the best-of-N quote (FR-16a), so it must close
                # against the best-of-N close. This said CONSENSUS until
                # 2026-12, and settling that way would have read the spread
                # between the two as closing-line value on every bet.
                price_source=clv.PriceSource.BEST,
                p_model=float(record["p_used"]),
                q_fair=float(record["q_fair"]),
                grade=str(record["grade"]),
                stake_fraction=float(record["stake_fraction"]),
                kelly_lambda=config.staking.kelly_lambda,
                w=float(config.w or 0.0),
                config_version=config.config_version,
                evidence=clv.Evidence(record["evidence"]),
                shown=bool(record["shown"]),
                now=ran_at,
            )
        )
        already.add(key)
        counts["flagged"] += 1
        counts["shown"] += bool(record["shown"])

    result.counts = counts
    if counts["skipped_old_price"]:
        result.warnings.append(
            f"{counts['skipped_old_price']} pick(s) not recorded: their price is older "
            f"than {MAX_PRICE_AGE}, so nobody could take it now. Did the capture fail?"
        )
    if counts["flagged"] == 0:
        result.reason = (
            f"{len(card)} selection(s) on the card and no new pick for today or "
            "tomorrow, so nothing to flag."
        )
    return result


#: The job runs right after a capture. An older price means that capture failed.
MAX_PRICE_AGE = timedelta(hours=6)


def _captured_at(capture_id: str) -> datetime:
    """`20261228T1353Z`, with a suffix when two sources were read in one minute."""
    return datetime.strptime(capture_id[:14], "%Y%m%dT%H%MZ").replace(tzinfo=UTC)


def _flagged_keys(ledger: clv.BetLedger) -> set[tuple[str, str]]:
    """Every (fixture, selection) ever recorded.

    A pick is recorded once, at its first price. Its match is looked at on two
    days, so a guard that forgot yesterday would count the same pick twice.
    """
    return {(entry.fixture_id, entry.selection) for entry in ledger.entries}


# --- settle_ledger ------------------------------------------------------------

def settle_ledger(
    *,
    now: datetime | None = None,
    scheduled_for: datetime | None = None,
    ledger_path: Path | None = None,
    results: pd.DataFrame | None = None,
    odds: pd.DataFrame | None = None,
    own_prices: list[dict] | None = None,
) -> JobResult:
    """Settle pending entries against played results (FR-26).

    A league pick closes at the archive's price and waits for it. A cup pick closes
    at the last price we saved near kickoff (`own_prices`). None can turn up later,
    so without one it gets its result and no closing price.

    Only entries that are still pending are touched, so a re-run is a no-op
    rather than a rewrite. An entry whose fixture has not been played yet is left
    alone — settling it early would fix a result that has not happened.

    Cross-source settlement is refused by `clv_tracker.settle` itself, and that
    refusal is surfaced here rather than caught and hidden: comparing a price
    taken at one source against a close from another measures a max-versus-mean
    spread, which this project has already once mistaken for +5.4% CLV on every
    selection in the book.
    """
    ran_at = _now(now)
    result = JobResult(job="settle_ledger", ran_at=ran_at.isoformat())

    warning = _schedule_warning(ran_at, scheduled_for)
    if warning:
        result.warnings.append(warning)

    ledger = clv.BetLedger(ledger_path or paths.bet_ledger_file())
    pending = ledger.pending()
    result.counts = {
        "entries": len(ledger),
        "pending": len(pending),
        "settled": 0,
        "unresolved": 0,
    }

    if not pending:
        result.reason = (
            "no pending entries. The ledger is empty because flag_card has "
            "nothing to flag while the decision config is unfitted."
            if len(ledger) == 0
            else "every entry is already settled; nothing to do."
        )
        log.info("settle_ledger: %s", result.reason)
        return result

    if results is None:
        results = _load_results()
    if results is None or results.empty:
        result.ok = False
        result.reason = (
            f"{len(pending)} entries are pending but no results table is "
            "available to settle them against. Leaving them pending rather than "
            "guessing."
        )
        return result

    closes = odds if odds is not None else _load_closing_odds()
    index = ClubIndex.load()
    if paths.fixtures_file().exists():
        # Newly promoted clubs have no alias yet; the fixture list supplies one.
        index = index.learn(results, pd.read_parquet(paths.fixtures_file()))
    played = _index_results(results, index)
    ties = scores.cup_results(results)
    saved = closing_odds.load() if own_prices is None else own_prices

    waiting = 0
    unpriced: list[str] = []
    unlisted: list[str] = []
    for entry in pending:
        _correct_price_source(entry)
        cup = entry.competition_id in closing_odds.CUPS
        match = ties.get(entry.fixture_id) if cup else _find_match(entry, played, index)
        if match is None:
            if _is_overdue(entry, ran_at):
                unlisted.append(entry.fixture_id)
            waiting += 1
            continue
        outcome = _one_x_two_result(entry.selection, match)
        if cup and outcome is not None:
            if not _settle_cup(entry, match, outcome, saved):
                unpriced.append(entry.fixture_id)
            result.counts["settled"] += 1
            continue
        quote = _closing_quote(entry, match["match_id"], closes)
        if quote is None or outcome is None:
            waiting += 1
            continue
        clv.settle(
            entry,
            odds_closing=quote[0],
            closing_price_source=clv.PriceSource(entry.price_source),
            result=outcome,
            q_fair_closing=quote[1],
        )
        result.counts["settled"] += 1

    result.counts["unresolved"] = waiting
    if result.counts["settled"]:
        ledger.rewrite()
    if waiting:
        result.reason = (
            f"{waiting} of {len(pending)} entries remain pending: settlement needs "
            "the result and, in a league, a closing price from football-data.co.uk, "
            "which publishes both a few days after the match."
        )
    if unpriced:
        result.warnings.append(
            f"{len(unpriced)} cup pick(s) settled without a closing price, because none "
            "was saved within 3 hours of kickoff. Is the odds timer on? "
            + ", ".join(sorted(unpriced)[:5])
        )
    if unlisted:
        # The failure this job hid for four months: it reported "they settle on a
        # later run" every day while no run could settle anything.
        result.warnings.append(
            f"{len(unlisted)} entries were flagged over {SETTLEMENT_GRACE_DAYS} days "
            "ago and still have no result. Either the results table is stale "
            "(run refresh_results) or the club names no longer match: "
            + ", ".join(sorted(unlisted)[:5])
        )
    return result


#: How long after flagging an entry may wait before its silence is a fault.
SETTLEMENT_GRACE_DAYS = 14


def _correct_price_source(entry: clv.LedgerEntry) -> None:
    """Relabel entries flagged before the price-source fix in `flag_card`.

    `flag_card` is the only writer and has only ever recorded `odds_max`, so a
    pending entry that says "consensus" is a best price under the wrong label.
    """
    if entry.price_source == str(clv.PriceSource.CONSENSUS):
        entry.price_source = str(clv.PriceSource.BEST)


def _is_overdue(entry: clv.LedgerEntry, ran_at: datetime) -> bool:
    flagged = datetime.fromisoformat(entry.ts_flagged)
    return (ran_at - flagged).days > SETTLEMENT_GRACE_DAYS


def _index_results(results: pd.DataFrame, index: ClubIndex) -> dict[tuple, dict]:
    """(competition, season, home, away) -> match, under canonical club names.

    A ledger entry holds openfootball's names and the results table holds
    football-data's, so joining on the raw strings finds nothing.
    """
    needed = {"season", "competition_id", "home_team", "away_team", "home_goals", "away_goals"}
    if not needed <= set(results.columns):
        return {}
    scored = results[results["home_goals"].notna() & results["away_goals"].notna()]
    return {
        (row["competition_id"], row["season"], row["home_team"], row["away_team"]): row
        for row in index.apply(scored).to_dict("records")
    }


def _settle_cup(
    entry: clv.LedgerEntry, match: dict, outcome: clv.Result, saved: list[dict]
) -> bool:
    """Settle at the last price saved near kickoff. False when there is none."""
    kickoff = scores.published_kickoff(match)
    price = kickoff and closing_odds.closing_price(saved, entry.fixture_id, kickoff)
    if not price:
        clv.settle_without_closing(entry, outcome)
        return False
    method = decision_config.config().devig_method(entry.competition_id)
    fair = devig([float(price["average"][name]) for name in ONE_X_TWO], method).probabilities
    side = entry.selection.removeprefix("1x2_")
    clv.settle(
        entry,
        odds_closing=float(price["best"][side]),
        closing_price_source=clv.PriceSource.BEST,
        result=outcome,
        q_fair_closing=float(fair[ONE_X_TWO.index(side)]),
        closing_captured_at=price["captured_at"],
    )
    return True


def _find_match(entry: clv.LedgerEntry, played: dict[tuple, dict], index: ClubIndex):
    parts = entry.fixture_id.split("|")
    if len(parts) != 4:
        return None
    competition_id, season, home, away = parts
    return played.get(
        (competition_id, season, index.canonical(home, season), index.canonical(away, season))
    )


def _closing_quote(
    entry: clv.LedgerEntry, match_id: str, closes: pd.DataFrame | None
) -> tuple[float, float] | None:
    """(closing price from the entry's own source, de-vigged closing probability)."""
    selection = entry.selection.removeprefix("1x2_")
    column = {"best": "odds_max", "consensus": "odds_avg", "sharp": "odds_pinnacle"}[
        entry.price_source
    ]
    if closes is None or closes.empty or selection not in ONE_X_TWO:
        return None
    rows = closes[
        (closes["match_id"] == match_id)
        & (closes["market"] == "1x2")
        & (closes["snapshot"] == "close")
    ].set_index("selection")
    if not set(ONE_X_TWO) <= set(rows.index):
        return None
    price = rows.loc[selection, column]
    consensus = rows.loc[list(ONE_X_TWO), "odds_avg"]
    if pd.isna(price) or consensus.isna().any():
        return None
    method = decision_config.config().devig_method(entry.competition_id)
    fair = devig(consensus.astype(float).to_numpy(), method).probabilities
    return float(price), float(fair[ONE_X_TWO.index(selection)])


ONE_X_TWO = ("home", "draw", "away")


def _one_x_two_result(selection: str, match: dict) -> clv.Result | None:
    """Only 1X2 is ever staked (`selection_rule.market_families`)."""
    side = selection.removeprefix("1x2_")
    if side not in ONE_X_TWO:
        return None
    margin = int(match["home_goals"]) - int(match["away_goals"])
    actual = "home" if margin > 0 else "away" if margin < 0 else "draw"
    return clv.Result.WON if side == actual else clv.Result.LOST


def _load_closing_odds() -> pd.DataFrame | None:
    odds = store.load("closing_odds")
    return None if odds.empty else odds


def _load_results() -> pd.DataFrame | None:
    """League and cup results: a tie in the DFB-Pokal is staked like any other."""
    frames = [f for f in (store.load("matches"), store.load("cups")) if not f.empty]
    if not frames:
        return None
    columns = [
        "match_id", "competition_id", "season", "date",
        "home_team", "away_team", "home_goals", "away_goals",
        # Cups only: what a cup pick finds its result and its kickoff by.
        "fixture_id", "kickoff_utc",
    ]
    return pd.concat([f.reindex(columns=columns) for f in frames], ignore_index=True)


# --- refresh_results ----------------------------------------------------------

def refresh_results(
    *, scheduled_for: datetime | None = None, now: datetime | None = None
) -> JobResult:
    """Fetch this season's results, closing odds, cups and xG (`data.refresh`)."""
    from statpitch.data import refresh

    ran_at = _now(now)
    result = JobResult(job="refresh_results", ran_at=ran_at.isoformat())
    warning = _schedule_warning(ran_at, scheduled_for)
    if warning:
        result.warnings.append(warning)
    try:
        report = refresh.refresh()
    except Exception as exc:
        log.exception("refresh_results failed")
        result.ok = False
        result.reason = f"league results could not be refreshed: {exc}"
        return result
    result.counts = report.added
    result.warnings.extend(report.problems)
    result.reason = f"results now run through {report.latest_result}"
    return result


# --- refresh_fixtures ---------------------------------------------------------

def refresh_fixtures(
    *, scheduled_for: datetime | None = None, now: datetime | None = None
) -> JobResult:
    """Rebuild the fixture list and its predictions (Roadmap §11.1).

    Both artifacts are claims about the future that decay: kickoff times move,
    rounds are drawn, and a precomputed prediction is only as current as the
    fixture list it was built from. Serving reads them at startup and cannot
    refresh them itself — NFR-2 forbids a network call on a request path — so
    something scheduled has to.

    Four steps now: rebuild, correct dates against API-Football, capture live
    prices, predict. The second is a no-op without a key; the third needs none.

    The steps are deliberately coupled. Rebuilding fixtures without
    re-predicting leaves `predictions.parquet` keyed on fixture ids that may no
    longer exist, and the API would answer a newly added fixture from the Elo
    fallback while reporting a fitted-model version for its neighbours. Whatever
    is written, the pair is consistent.

    Idempotent in the way that matters here: rebuilding produces the same rows
    for the same upstream data, so a re-run is a no-op rather than a duplicate.
    Unlike the ledger jobs there is nothing append-only to protect — these
    artifacts are derived, and the correct response to a bad one is to rebuild.
    """
    ran_at = _now(now)
    result = JobResult(job="refresh_fixtures", ran_at=ran_at.isoformat())
    warning = _schedule_warning(ran_at, scheduled_for)
    if warning:
        result.warnings.append(warning)

    from statpitch import paths

    before = 0
    if paths.fixtures_file().exists():
        before = len(pd.read_parquet(paths.fixtures_file()))

    # Imported here rather than at module scope: these pull in the scrapers, and
    # `tests/test_deployment.py` asserts the serving path imports nothing outside
    # requirements-serving.txt. `jobs` is on that path via the API's job routes.
    import runpy
    import sys

    # Order is load-bearing. build_fixtures REBUILDS the list from openfootball,
    # so correcting dates before it would be overwritten; precompute keys on the
    # corrected dates, so correcting after it would leave predictions filed under
    # the provisional ones. The corrections belong strictly between the two.
    #
    # collect_live_odds sits with them for exactly that reason, and it was put
    # here after watching a refresh discard its work: it derives a
    # bookmaker-confirmed kickoff for every priced fixture, and a rebuild started
    # two minutes later reverted all 38 of them. Its *prices* survived, because
    # `openfootball.fixture_id` deliberately excludes the date, so the odds
    # remain keyed to the right fixture across a rebuild — but the date
    # correction is derived state and has to be re-derived inside the job.
    #
    # It runs after collect_fixtures so its keyless, current-season kickoffs win
    # over whatever the credentialled collector could or could not confirm.
    for script, label in (
        ("scripts/build_fixtures.py", "fixtures"),
        ("scripts/collect_fixtures.py", "date correction"),
        ("scripts/collect_live_odds.py", "live odds"),
        ("scripts/precompute_predictions.py", "predictions"),
        ("scripts/build_card.py", "card"),
    ):
        try:
            # `run_path` executes in THIS process, so a script reading sys.argv
            # sees the JOB's arguments: build_fixtures.py received the literal
            # "refresh_fixtures" and argparse rejected it. Scrubbing argv is what
            # makes "run this script" mean the same thing here as on a shell.
            saved_argv = sys.argv
            sys.argv = [script]
            try:
                runpy.run_path(script, run_name="__main__")
            finally:
                sys.argv = saved_argv
        except SystemExit as exit_code:
            if exit_code.code not in (0, None):
                result.ok = False
                result.reason = f"{label} step exited {exit_code.code}"
                return result

    after = len(pd.read_parquet(paths.fixtures_file()))
    predictions = 0
    predictions_path = paths.processed_dir() / "predictions.parquet"
    if predictions_path.exists():
        predictions = len(pd.read_parquet(predictions_path))

    result.counts = {
        "fixtures_before": before,
        "fixtures_after": after,
        "predictions": predictions,
    }
    if predictions != after:
        # Not fatal — a fixture whose clubs cannot be rated still belongs in the
        # list — but a growing gap means the two artifacts are drifting apart.
        result.warnings.append(
            f"{after} fixtures but {predictions} predictions; the difference will "
            "be answered from the Elo fallback and reported as such per fixture"
        )
    return result


# --- entry point --------------------------------------------------------------

JOBS: dict[str, Callable[..., JobResult]] = {
    "flag_card": flag_card,
    "settle_ledger": settle_ledger,
    "refresh_fixtures": refresh_fixtures,
    "refresh_results": refresh_results,
}


def run(name: str, *, scheduled_for: datetime | None = None) -> JobResult:
    """Run a job by name. Raises rather than exiting, so tests can call it."""
    if name not in JOBS:
        raise JobError(f"unknown job {name!r}; expected one of {sorted(JOBS)}")
    return JOBS[name](scheduled_for=scheduled_for)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=sorted(JOBS))
    parser.add_argument(
        "--scheduled-for",
        help="ISO timestamp of the cron slot this run belongs to, so a delayed "
             "run is reported instead of silently mislabelling its snapshot",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    scheduled = (
        datetime.fromisoformat(args.scheduled_for) if args.scheduled_for else None
    )
    result = run(args.job, scheduled_for=scheduled)
    print(result.summary())
    return 0 if result.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
