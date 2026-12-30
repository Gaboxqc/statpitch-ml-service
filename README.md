# StatPitch v2

Calibrated club-football prediction and decision layer for Europe's major leagues,
domestic cups and continental competitions — built on free data sources only.

Specs live in `docs/`: `01_Requirements.md`, `02_Design.md`, `03_Tasks.md`. Every
module traces back to an FR/NFR and a design section; the docstrings carry those
references so the code and the spec stay legible together.

> **The model was rebuilt in December 2026.** It now learns its own club ratings
> from every result, shot and past price, covers all eight leagues, and closes about
> half the previous gap to the closing line (+0.0198 to +0.0104 log-loss). The same
> work found that live predictions had been made without form data, and that no
> results had arrived since September. See MODEL_CARD §14.
>
> **The headline result is still negative, and it is the point.** The market-shrinkage
> weight `w` fits at **0.000** on both criteria — this model does not beat the
> closing line, and contributes nothing to any selection it makes: `p_used` is
> the market's own probability and `model_edge` is exactly zero on every row.
> What survived measurement is closing line value on **Pinnacle**-referenced
> selections (+0.51%, t=7.53 clustered, five seasons). That is what is now being
> run live — every reference the *keyless* feed carries was tested and none
> clears the ≥2-season bar (`data/selection_rule_study.json`); The Odds API
> publishes Pinnacle itself. Read
> **[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)** before anything else.
>
> **Staking is now ENABLED**, under an explicitly *experimental* selection rule:
> back the best available quote when it beats Pinnacle's de-vigged fair value,
> 1X2 only, three per day. That rule has five seasons of measured CLV; the
> 25-book price panel it runs on has none, so every selection is emitted with
> `config_status=experimental`. See MODEL_CARD §11.
>
> Advisory only (NFR-11): no bookmaker integration, no wagers, no funds.

## Layout

```
src/statpitch/
  paths.py             Canonical filesystem layout (Design §8)
  taxonomy.py          Competition taxonomy, season/stage-aware format resolution (§2)
  decision_config.py   Typed, versioned Decision Layer parameters (NFR-12)
  quota.py             API-Football 100/day request budget (NFR-9, Design §3.2)
  data/
    http.py            Polite, cached, rate-limited HTTP (NFR-5)
    football_data.py   football-data.co.uk results, xG + full odds set (Design §3.1)
    football_data_live.py  Pre-match prices for upcoming fixtures, same publisher
    club_elo.py        As-of-date strength ratings, reported name reconciliation
    openfootball.py    Domestic cups + UCL/UEL, with ET and shootout columns kept apart
    espn.py            UCL, UEL and DFB-Pokal matches and 90-minute results; no key
    odds_api.py        The four other cups; needs a key, /events is free
    understat.py       xG up to 2025/26; no longer called, the site went offline
    identity.py        One name per club, whichever source spelled it
    store.py           Archive plus a folder per later season; refuses to shrink
    refresh.py         Fetches the current season, daily
  features/
    pipeline.py        One path to feature rows, for training and live prediction
    build.py           Single chronological pass — the leakage guarantee (NFR-10)
  models/
    dixon_coles.py     The score matrix: one source of truth for ~60 markets (§6.1)
    ratings.py         Attack and defence ratings learned online, from four signals
    implied_goals.py   The goal rates a past closing price implies
    rating_glm.py      Poisson regression on the ratings: the linear half
    goals.py           Boosted trees blended with the regression; the goal model
    snapshot.py        The ratings in a form the API can carry without xgboost
    training.py        Walk-forward validation, paired and against the market
    versions.py        What each trained model records, and the promotion gate
    tracking.py        Training runs, model versions and the live label in MLflow
    live.py            models/live.json: the live model, readable without MLflow
    calibration.py     Reliability curves and ECE (FR-16b)
    entrant_prior.py   Entry-round Elo prior for unrated cup clubs (FR-9)
    knockout.py        Extra time and shootouts, measured not assumed (FR-8, FR-7)
    bracket.py         Fixed brackets vs random redraws — not interchangeable (FR-20)
  decision/
    devig.py           Proportional, power, Shin (FR-28)
    devig_selection.py Empirical selection that refuses non-significant winners
    shrinkage.py       p_used = w·p_model + (1−w)·q_fair — the truth serum
    market_engine.py   86 selections, each with a full payoff distribution (FR-23)
    value.py           Edge decomposed into price and model, which never mix (FR-16a)
    bet_grader.py      Confidence that falls as the apparent edge grows (FR-25/33)
    staking.py         Kelly over payoff distributions, correlation-aware (FR-27)
    clv_tracker.py     Every pick, labelled; refuses cross-source CLV (FR-26/29)
  serving/
    predictor.py       Format-aware inference, artifacts loaded once (§5.3, §7)
    app.py             FastAPI; refusals carry the measurement behind them
  ops/
    jobs.py            Results, fixtures, flagging, settlement; idempotent
    health.py          What is broken: results, jobs, keys, the odds timer, MLflow
    alerts.py          One GitHub issue per problem; closes when it is gone
data/
  competitions.json    16 competitions, incl. the odds_coverage gate
  decision_config.json Experimental: the Pinnacle rule, and what it does not claim
  processed/           matches_clean, closing_odds, elo_ratings_all, …
  processed/season/    A folder per season since the archive, 2026/ for 2026/27.
                       refresh-results.yml rewrites the current one daily
  processed/live_odds.parquet  Append-only capture log of pre-match prices
  processed/card.parquet       Graded selections; empty slate, computed reason
  live/predictions/    Predictions saved before kickoff; lines are only ever added
  live/scores/         How each did after the match, next to the closing odds; same rule.
                       `GET /performance` serves the totals
  live/closing_odds/   Prices saved within 3 hours of kickoff; likewise
docs/05_Gaps_and_Plan.md  The three blockers on bets, and the plan to clear them
docs/MODEL_CARD.md     What was measured, what failed, and what it means
docs/BUG_STORIES.md    Three real bugs: cause, impact, fix, with scripts to replay them
docs/DEPLOYMENT.md     Scheduled jobs, Render blueprint, and the free-tier limits
render.yaml            Free-plan blueprint; read-only, serving deps only
Dockerfile             The same API in a container, for a laptop and CI
.github/workflows/     CI and the scheduled jobs (docs/DEPLOYMENT.md)
tests/                 Offline; no test touches the network
```

## Setup

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt && .venv/Scripts/python.exe -m pip install -e . --no-deps
```

Use Python 3.11, as CI does. `requirements.txt` holds exact versions and is
generated: to add or update a package, edit `requirements.in` and run the
commands at its top. Another Python version installs different ones.

Run the suite:

```bash
.venv/Scripts/python.exe -m pytest
```

Ingest the archive (downloads are cached; re-runs do not re-hit the origin):

```bash
.venv/Scripts/python.exe -m statpitch.data.football_data
```

Add `--dry-run` to parse and report without writing, or `--force` to re-download
rather than reuse the cache. Re-running over cached files is how a parser change
is picked up — `odds_bfe` was added that way.

Train, and see how it compares with the closing line
(about two minutes; `--dry-run` writes nothing):

```bash
python scripts/train.py --dry-run
```

### Training runs

The monthly Retrain job records every run in MLflow: settings, input checksums,
commit, scores per season and the gap to the closing odds. The records live in a
Neon Postgres project of their own, and there is no MLflow server. To look at
them, put the connection string in `.env` as `MLFLOW_BACKEND_STORE_URI` (see
`.env.example`) and open the screen on your computer:

```bash
uvx --with "psycopg[binary]" mlflow@3.19.0 --env-file .env ui
```

Without a copy of this repo, leave out `--env-file .env` and set
`MLFLOW_BACKEND_STORE_URI` in the terminal instead.

Then go to http://127.0.0.1:5000/#/experiments/1/runs. Opening `goal-model` from
the home page lands on MLflow's page for AI chat apps instead, which looks empty.

Each model that went live also carries its record in its release file, as
`training.json`. If the database were ever lost, those files would still say how
every published model was trained. Models published before that existed don't have
that file; their records are in Git history (`git show 62666f2:models/registry.json`).

### Which model is live

`models/live.json` names it, and the daily predictions read only that file, so they
run when MLflow's database is down. A Retrain compares its new model with the live
one. If the new one is worse, MLflow keeps the reason in the run's `gate_reason` tag
and nothing else changes. If not, the job uploads the model file, pushes `live.json`
with the new predictions, and moves the `live` label in MLflow last. A failure before
the push leaves the old model live everywhere.

To go back to an earlier model, start the "Promote a model" job from the Actions tab
and type its version. The next Retrain can replace it again if its own model is not
worse. The same job repairs a label that was left behind: a Retrain refuses to start
while `live.json` and MLflow disagree, and says which versions they name.

New versions are called `statpitch-<date>-<commit>`. Those trained before
28 December 2026 keep their `goals-` names, because their releases point to them.

Keep the version equal to `mlflow-skinny` in `requirements.txt`: a newer screen asks to change the
database, and the job could then no longer write to it.

## Run the API with Docker

```bash
docker compose up --build
```

Then open http://localhost:8001/docs. It needs only
[Docker](https://docs.docker.com/get-started/get-docker/), no Python and no keys.
Stop it with Ctrl+C. The data is copied into the image, so run the same command
again after `git pull`.

## Current state

Phases 0–9 complete, plus Plan Phases A–F and the December 2026 model rebuild.
Tests are all offline.

Covers the Premier League, LaLiga, Bundesliga, Serie A, Ligue 1 and — since
2026-09 — the Primeira Liga, Eredivisie and Süper Lig, plus five domestic cups
and UCL/UEL. The eight leagues are the ones with free closing odds and so the
only ones where a pick can have a stake; see `odds_coverage` in
`data/competitions.json`. UCL, UEL and the DFB-Pokal get Experimental picks only.

| Layer | Item | Status |
|---|---|---|
| 0 | Taxonomy for 16 competitions, format resolved by stage and season | done |
| 0 | `decision_config.json`, versioned, refuses to stake while placeholder | done |
| 0 | API-Football quota guard, before any real API call exists | done |
| 1 | football-data.co.uk, Club Elo, openfootball cups, Understat xG | done |
| 2 | Leakage-safe chronological feature build | done |
| 3 | Dixon-Coles matrix, Poisson goal model, calibration | done |
| 3 | Extra time + shootouts (FR-8), bracket simulator (FR-20) | done |
| 5 | **`w` checkpoint — fits at 0.000** | done |
| 5.5 | Market engine, value, grading, staking, CLV ledger | done |
| 7 | Format-aware predictor + FastAPI serving layer | done |
| 8 | Model card | done |
| 9 | Scheduled jobs, CI, Render blueprint | done |
| A | Live pre-match prices, keyed to the fixture list ([plan](docs/05_Gaps_and_Plan.md)) | done |
| B | Card built from prices + predictions; slate routes read it | done |
| C | Sharp-reference study — **no tradeable rule clears the 2-season bar** | done |
| D | Cup fixtures: ESPN for three cups + Odds API client for the other four | done |
| E | Daily odds capture on its own schedule; model card corrected | done |
| F | Pinnacle prices live; daily bets under an **experimental** rule | done |

Ingested: **64,795 matches** — 59,079 league (1993/94–), 5,716 cup and
continental — **417,631 tidy odds rows**, **1,274,186 Club Elo rating intervals**
across 428 clubs, and Understat xG joined on **100.0%** of covered fixtures.
**90,980 feature rows**, 77 model inputs.

### What the evaluation says

On identical matches, 2016/17 to 2023/24, each season predicted from earlier ones:

| | matches | gap to the closing line (log-loss) |
|---|---|---|
| previous model, five leagues | 8,920 | +0.0198 |
| **rebuilt model, eight leagues** | 13,677 | **+0.0104** |

The final test on 2024/25, a season kept out of every decision and scored once,
gives **+0.0115** against the previous recipe's +0.0246 on 2,692 matches.

For the previous model, `w` = 0.000, CI [0.000, 0.100] on log-loss and [0.000, 0.215] on log-growth. The
blend is the market, and refitting it for the new model gives zero again. The full account — what was tried against this, what the
odds-coverage gap means, and the eight corrections to the spec — is in the
[model card](docs/MODEL_CARD.md).

### Known limitation in the Elo table

Club Elo rates only the top two tiers, contradicting FR-9 and Requirements §7.1.
Clubs below that return an *empty CSV rather than a 404*, which is why the gap is
easy to miss. Deeper cup entrants are handled by a fitted entry-round prior
instead: FA Cup round-3 entrants come back at 1790 Elo against round-1's 1331, a
460-point tier separation recovered from results rather than assumed.

## Deployment

Scheduled GitHub Actions jobs and one Render web service, all free-tier.
Full detail, including the failure modes they are built around, is in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

```bash
python -m statpitch.ops.jobs flag_card
```

Three things worth knowing before relying on any of it:

- **The jobs flag nothing today, and say so.** `w` is 0.000 and the decision
  config is unfitted, so there is nothing to stake. Both jobs still run and both
  emit a reason, because a job that silently produces an empty result is
  indistinguishable from one that is broken.
- **The free Render instance spins down after ~15 minutes.** The warm path is
  3.9 ms against NFR-2's ~200 ms budget; the first request after idle is tens of
  seconds. That is a plan limit, not a code path, and there is deliberately no
  keep-alive ping to hide it.
- **The deployed API is read-only.** A free instance's disk is ephemeral, so a
  ledger write would succeed and then vanish. `BetLedger` refuses writes under
  `STATPITCH_READ_ONLY`; the ledger is owned by the scheduled job that commits it.

## Three findings from Phase 1 that change the plan

These came out of checking the live files rather than trusting the spec's
description of them, and all three are now enforced in code and tests.

**1. Consensus closing odds start in 2019/20, not at the start of the archive.**
Requirements §7.3 describes the `C`-suffixed closing columns as if they run the
length of the data. They do not. There are three schema eras:

| era | seasons | consensus pre-close | consensus close | AH | kickoff time |
|---|---|---|---|---|---|
| legacy | …–2004/05 | none | none | none | no |
| betbrain | 2005/06–2018/19 | `BbAv*` / `BbMx*` | none | `BbAHh` | no |
| modern | 2019/20– | `Avg*` / `Max*` | `AvgC*` / `MaxC*` | `AHh` | yes |

CLV, de-vig selection and the whole Decision Layer need consensus *closing* odds,
so they are confined to 2019/20 onward. Combined with the ban on pooling across
the 23/07/2025 Pinnacle break, the clean backtest window is **2019/20–2024/25**:
10,707 matches over 6 seasons. That comfortably clears the "≥2 full seasons" bar
in Requirements §8.3, but it is a quarter of the archive, not all of it. The
earlier seasons remain fully usable for *training* — it is the market benchmark
that is window-limited.

**2. Pinnacle's own closing price reaches back to 2012/13**, which gives
calibration and RPS work a 13-season runway on a single-book benchmark. It is not
a consensus and is typed separately, but Requirements §7.3 only licenses Pinnacle
as a sharp benchmark *before* 2025/26 — exactly the window it covers.

**3. Nine files (2002/03–2004/05) have rows wider than their header.** Left
unhandled they cost ~3,200 matches, silently, because the parse failure is caught
per-file. The overflow is always trailing empty commas, so it is trimmed — but
only after checking the discarded fields are actually empty, and a row that would
lose real data is dropped loudly instead.

## Two conventions worth knowing before reading the code

**Fair probability and available price never share a column.** `odds_avg`
(consensus) is what fair probability is derived from; `odds_max` is the price
actually obtainable. Max-of-N is above consensus by construction, so de-vigging it
fabricates edge — FR-16a, and the separation is structural rather than a comment.

**Reconstructed panel prices are never written into the published consensus
columns.** Individual books span all 25 seasons while the published `Avg*`/`Max*`
only start in 2005/06, so `odds_panel_avg` / `odds_panel_max` carry a panel
reconstruction that extends the price series backwards. Measured against 2024/25,
the 7-book panel average runs **+0.038 above** the published ~30-book consensus —
a small but systematic gap, which is precisely why the two stay in separate
columns.
