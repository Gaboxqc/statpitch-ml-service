"""Risk-managed Kelly staking (FR-27, FR-24, Design §6.5).

Four things happen here, in order: the model's probability is shrunk toward the
market, a Kelly fraction is solved over the selection's full payoff distribution,
the result is scaled by grade and by lambda and capped, and — for a slate of
simultaneous bets — the whole allocation is solved jointly rather than one bet at
a time.

Log-growth is the right objective for SIZING. It is not what this project
measured as the right criterion for SELECTING
=============================================

Design §6.5 is correct that a compounding bankroll should be sized by expected
logarithmic growth: full Kelly on an estimated probability is a bankruptcy
machine, and log-growth is what fractional Kelly is a fraction *of*. Nothing
below disputes that.

FR-24 goes further and argues log-growth should also *rank* candidate selections,
on the grounds that "EV always crowns the longshot". That part did not survive
measurement here. Ranking a fixture's markets by log-growth returned -3.27%
against -2.12% for ranking by EV, and both lost to committing to one market in
advance (+0.13%). The reason is that at capped quarter-Kelly stakes growth is
nearly monotone in EV, so the ranking criterion is second-order — while both
rank on model-versus-market disagreement, which is what actually does the damage.

So `rank_by_growth` exists and is correct, and `best_bet` is available because
FR-24 asks for it. Neither is recommended as a selection rule on this evidence.

Nothing stakes from an unfitted config
======================================

`w` is unfitted in the shipped configuration, and a stake sized from placeholder
parameters is indistinguishable from a real one. Every entry point that produces
a stake calls `require_fitted()` first.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from statpitch.decision.bet_grader import GradedBet
from statpitch.decision.market_engine import Payoff
from statpitch.decision.value import ValueAssessment, _rescale
from statpitch.decision_config import DecisionConfig

log = logging.getLogger(__name__)

#: Kelly is solved on [0, this]. A fraction above one is leverage, which the
#: bankroll model does not represent.
MAX_KELLY = 1.0

#: Below this the stake is not worth placing, and rounding noise dominates.
MIN_STAKE = 5e-4

#: Hard ceiling on total slate exposure, independent of the matchday cap. A slate
#: staking the whole bankroll is one correlated loss from ruin, and the log
#: objective is undefined at zero wealth.
MAX_TOTAL_EXPOSURE = 0.95


class StakingError(RuntimeError):
    pass


# --- log growth ---------------------------------------------------------------

def log_growth(payoff: Payoff, odds: float, fraction: float) -> float:
    """Expected log bankroll multiplier for staking `fraction` at `odds`.

    Computed over the full outcome distribution rather than the two-outcome form,
    which is what makes pushes and quarter lines correct: a half-loss costs half
    the stake, and a push costs nothing. The two-outcome formula has nowhere to
    represent either, so it would misprice every Draw No Bet, whole-line total and
    quarter-line handicap in the book.
    """
    if fraction <= 0:
        return 0.0
    total = 0.0
    for probability, payout in payoff.outcomes(odds):
        if probability <= 0:
            continue
        wealth = 1.0 + fraction * payout
        if wealth <= 0:
            return -math.inf
        total += probability * math.log(wealth)
    return total


def kelly_fraction(payoff: Payoff, odds: float) -> float:
    """Growth-maximising stake fraction, solved numerically.

    A closed form exists for a two-outcome bet, but not once pushes and half
    outcomes enter, so the general case is solved directly. Returns zero when no
    positive fraction improves on not betting.
    """
    if payoff.expected_return(odds) <= 0:
        return 0.0

    result = minimize_scalar(
        lambda f: -log_growth(payoff, odds, f),
        bounds=(0.0, MAX_KELLY),
        method="bounded",
    )
    if not result.success:
        return 0.0
    return float(max(0.0, result.x))


# --- shrinkage ----------------------------------------------------------------

def shrink(p_model: float, q_fair: float, w: float) -> float:
    """p_used = w * p_model + (1 - w) * q_fair (Design §6.5).

    `w` is fitted, never assumed. In this project it fitted at zero, which means
    `p_used` collapses to the market's own probability and every Kelly fraction
    below is computed against the consensus rather than against the model.
    """
    if not 0.0 <= w <= 1.0:
        raise StakingError(f"w must lie in [0, 1], got {w}")
    return w * p_model + (1.0 - w) * q_fair


# --- single-bet staking -------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Stake:
    key: str
    fraction: float
    kelly: float
    growth: float
    p_used: float
    odds: float
    grade: str

    @property
    def is_placed(self) -> bool:
        return self.fraction >= MIN_STAKE


def stake_for(
    assessment: ValueAssessment,
    graded: GradedBet,
    *,
    w: float,
    kelly_lambda: float = 0.25,
    cap_per_bet: float = 0.02,
    odds_ceiling: float = 8.0,
    grade_multipliers: dict[str, float] | None = None,
) -> Stake:
    """Size one bet: shrink, solve Kelly, scale by grade and lambda, cap."""
    multiplier = graded.stake_multiplier(grade_multipliers)
    p_used = shrink(assessment.p_model, assessment.q_fair, w)

    if not graded.is_stakeable or multiplier <= 0 or assessment.o_avail > odds_ceiling:
        return Stake(assessment.key, 0.0, 0.0, 0.0, p_used, assessment.o_avail,
                     graded.grade.value)

    payoff = _rescale(assessment.payoff, p_used)
    kelly = kelly_fraction(payoff, assessment.o_avail)
    fraction = min(kelly * kelly_lambda * multiplier, cap_per_bet)
    if fraction < MIN_STAKE:
        fraction = 0.0

    return Stake(
        key=assessment.key,
        fraction=fraction,
        kelly=kelly,
        growth=log_growth(payoff, assessment.o_avail, fraction),
        p_used=p_used,
        odds=assessment.o_avail,
        grade=graded.grade.value,
    )


# --- ranking (FR-24) ----------------------------------------------------------

def rank_by_growth(stakes: list[Stake]) -> list[Stake]:
    """Order selections by log-growth at their Kelly-optimal stake (FR-24).

    Correct as an ordering. Not recommended as a selection rule — see the module
    docstring: ranking a fixture's markets this way measured worse than ranking by
    EV, and both worse than not selecting at all.
    """
    return sorted(stakes, key=lambda s: s.growth, reverse=True)


def best_bet(stakes: list[Stake]) -> Stake | None:
    ranked = [s for s in rank_by_growth(stakes) if s.is_placed]
    return ranked[0] if ranked else None


# --- caps ---------------------------------------------------------------------

def apply_matchday_cap(stakes: list[Stake], cap: float = 0.10) -> list[Stake]:
    """Scale a slate down proportionally if its total exposure exceeds `cap`."""
    total = sum(s.fraction for s in stakes)
    if total <= cap or total <= 0:
        return stakes
    scale = cap / total
    log.info("staking: slate exposure %.4f exceeds cap %.4f, scaling by %.3f",
             total, cap, scale)
    return [
        Stake(s.key, s.fraction * scale, s.kelly, s.growth, s.p_used, s.odds, s.grade)
        for s in stakes
    ]


# --- simultaneous allocation (Design §6.5 step 4) -----------------------------

@dataclass
class SlateBet:
    """One candidate in a simultaneous allocation."""

    key: str
    odds: float
    payoff: Payoff
    p_used: float
    fixture_id: str
    #: What the grade leaves of the stake: 1 for A, 0.5 for B, 0.25 for C.
    grade_multiplier: float = 1.0
    #: True for home, draw and away picks: at most one of them wins a match.
    exclusive: bool = False


def match_outcomes(bets: list[SlateBet]) -> list[tuple[np.ndarray, np.ndarray]]:
    """What each match can pay: the probabilities, and one row of returns for each.

    A row holds a return for every bet of the slate, zero for other matches' bets.

    Picks on the result of one match exclude each other, so home and away never
    win together. Bets of other kinds are read off one shared scale from best to
    worst, which makes them win together. That is right for two versions of one
    bet and only a rough guess for two different markets, but the selection rule
    stakes nothing except the match result.
    """
    by_match: dict[str, list[int]] = {}
    for j, bet in enumerate(bets):
        by_match.setdefault(bet.fixture_id, []).append(j)

    found = []
    for columns in by_match.values():
        if len(columns) > 1 and all(bets[j].exclusive for j in columns):
            wins = [bets[j].p_used for j in columns]
            probabilities = np.array([*wins, max(0.0, 1.0 - sum(wins))])
            returns = np.zeros((len(probabilities), len(bets)))
            returns[:, columns] = -1.0
            for row, j in enumerate(columns):
                returns[row, j] = bets[j].odds - 1.0
        else:
            scales = []
            for j in columns:
                outcomes = _rescale(bets[j].payoff, bets[j].p_used).outcomes(bets[j].odds)
                scales.append((np.cumsum([p for p, _ in outcomes]), [r for _, r in outcomes]))
            edges = np.unique(np.concatenate([[0.0, 1.0], *(ends for ends, _ in scales)]))
            edges = edges[edges <= 1.0]
            probabilities = np.diff(edges)
            middles = (edges[:-1] + edges[1:]) / 2.0
            returns = np.zeros((len(probabilities), len(bets)))
            for j, (ends, payouts) in zip(columns, scales, strict=True):
                index = np.searchsorted(ends, middles).clip(max=len(payouts) - 1)
                returns[:, j] = np.array(payouts)[index]
        found.append((probabilities, returns))
    return found


#: Points and weights of the integral in `slate_growth`.
_NODES, _WEIGHTS = np.polynomial.laguerre.laggauss(60)


def slate_growth(
    fractions: np.ndarray, matches: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[float, np.ndarray]:
    """E[ln(1 + sum f_k r_k)] over every combination of results, and its gradient.

    Ten matches have thousands of combinations and twenty have millions, so they
    aren't listed. A logarithm can be written as an integral,

        ln W = integral over t > 0 of (exp(-t) - exp(-t W)) / t

    and the average of exp(-t W) over independent matches is the product of each
    match's own average. That needs only a few results per match.

    This replaced 4,000 random draws. Edges here are about 1%, and the average of
    4,000 draws is off by more than that, so luck chose which picks got a stake.
    """
    parts = []
    for probabilities, returns in matches:
        weighted = np.exp(-np.outer(_NODES, returns @ fractions)) * probabilities
        parts.append((weighted.sum(axis=1), weighted @ returns))
    product = np.prod([average for average, _ in parts], axis=0)
    growth = float(np.sum(_WEIGHTS * (1.0 - product) / _NODES))
    gradient = sum((_WEIGHTS * product / average) @ slope for average, slope in parts)
    return growth, np.asarray(gradient)


def allocate_slate(
    bets: list[SlateBet],
    *,
    kelly_lambda: float = 1.0,
    cap_per_bet: float = 0.02,
    cap_matchday: float = 0.10,
) -> dict[str, float]:
    """The stake of every bet in the slate, as a fraction of the bankroll.

    First the full Kelly fractions, solved together: sequential Kelly sizes each
    bet as though it were the only one, so a matchday holding several bets on the
    same favourite ends up with far more exposure to that one outcome than any
    single Kelly fraction implies. Then, as Design §6.5 step 3 has it, each is
    multiplied by its grade and by lambda, and only then capped.

    The same bets always get the same stakes, in whatever order they come.
    """
    if not bets:
        return {}

    matches = match_outcomes(bets)

    def negative_growth(fractions: np.ndarray) -> tuple[float, np.ndarray]:
        growth, gradient = slate_growth(fractions, matches)
        return -growth, -gradient

    n = len(bets)
    # No bet gets more than it would alone. Home and away picks on one match
    # insure each other, so the solution would raise both (Man City's by 2.8
    # times on 2026-12-28), and with a draw pick too it would stake about 2% of
    # the bankroll on each of the three, however small the edge. That holds only
    # for someone who gets every one of those best prices, and best prices that
    # cover a whole match weren't all available at once (`max_book_sum` in card.py).
    alone = [kelly_fraction(_rescale(bet.payoff, bet.p_used), bet.odds) for bet in bets]
    # A slate staking the whole bankroll can be wiped out by one correlated loss,
    # and the log objective is undefined there.
    result = minimize(
        negative_growth, np.zeros(n), jac=True, method="SLSQP",
        bounds=[(0.0, min(limit, MAX_TOTAL_EXPOSURE)) for limit in alone],
        constraints=[{"type": "ineq", "fun": lambda f: MAX_TOTAL_EXPOSURE - float(np.sum(f))}],
        options={"maxiter": 500, "ftol": 1e-14},
    )
    if not result.success:
        log.warning(
            "staking: no stake on any of %d bet(s), because the calculation failed: %s",
            n, result.message,
        )
        return {bet.key: 0.0 for bet in bets}

    multipliers = np.array([bet.grade_multiplier for bet in bets])
    stakes = np.clip(result.x * multipliers * kelly_lambda, 0.0, cap_per_bet)
    total = float(stakes.sum())
    if total > cap_matchday:
        stakes = stakes * (cap_matchday / total)
    return {
        bet.key: float(stake) if stake >= MIN_STAKE else 0.0
        for bet, stake in zip(bets, stakes, strict=True)
    }


# --- lambda frontier ----------------------------------------------------------

@dataclass(frozen=True, slots=True)
class FrontierPoint:
    kelly_lambda: float
    median_growth: float
    max_drawdown: float
    ruin_probability: float


def lambda_frontier(
    returns: np.ndarray,
    fractions: np.ndarray,
    lambdas: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00),
    *,
    ruin_threshold: float = -0.5,
) -> list[FrontierPoint]:
    """Growth against drawdown across Kelly fractions (Design §6.5 step 3).

    Publishing the curve is more informative than asserting a single lambda:
    quarter Kelly captures most of the long-run growth for a fraction of the
    drawdown, and that trade-off is only visible as a curve.
    """
    out = []
    for lam in lambdas:
        scaled = fractions * lam
        path_returns = returns @ scaled
        wealth = np.cumprod(1.0 + path_returns)
        peak = np.maximum.accumulate(wealth)
        drawdown = float(np.min(wealth / peak - 1.0)) if len(wealth) else 0.0
        out.append(
            FrontierPoint(
                kelly_lambda=lam,
                median_growth=float(np.median(np.log(np.clip(1 + path_returns, 1e-9, None)))),
                max_drawdown=drawdown,
                ruin_probability=float(np.mean(wealth / peak - 1.0 <= ruin_threshold)),
            )
        )
    return out


# --- the gate -----------------------------------------------------------------

@dataclass
class StakingEngine:
    """Config-bound staking, gated on the parameters actually being fitted."""

    config: DecisionConfig
    _w: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.config.require_fitted("size stakes")
        self._w = float(self.config.w or 0.0)

    def stake(self, assessment: ValueAssessment, graded: GradedBet) -> Stake:
        staking = self.config.staking
        return stake_for(
            assessment, graded,
            w=self._w,
            kelly_lambda=staking.kelly_lambda,
            cap_per_bet=staking.cap_per_bet,
            odds_ceiling=self.config.guardrails.odds_ceiling,
            grade_multipliers=self.config.grading.stake_multiplier,
        )
