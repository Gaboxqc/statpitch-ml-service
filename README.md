# StatPitch: prediction service

Predicts European club football, compares every prediction with the bookmakers'
closing odds, and publishes the result, good or bad. It runs in production on free
services only.

**See it live:** [website](https://www.gabrielmayorga.dev/statpitch) ·
[API docs](https://statpitch-api.onrender.com/docs) ·
[results so far](https://statpitch-api.onrender.com/performance)
(the API sleeps when nobody uses it, so the first answer can take a minute)

> **The model does not beat the closing odds.** On 2024/25, a season kept out of every
> decision and scored once, its log loss was 0.0115 worse. The
> [model card](docs/MODEL_CARD.md) says how that was measured and what was tried.
>
> StatPitch gives information only: no bookmaker integration, no wagers, no funds.

## What it does

| Part | How it works |
|---|---|
| **Predictions** | Club ratings learned from goals, shots, xG and past prices feed a Poisson regression and boosted trees, then a Dixon-Coles score matrix. The European cups have a [model of their own](decisions/007-european-model.md). |
| **MLflow** | Every training run and model version is recorded: settings, data checksums, commit, log loss, Brier score, calibration error and the gap to the closing odds. A new model that is worse is refused, with the reason. |
| **Live evaluation** | Each prediction is saved in Git before kickoff, and CI fails if a saved line is edited. After the match it gets a log loss and a Brier score, next to the closing odds. `GET /performance` and the website show the totals. |
| **Alerts** | A daily health check opens a GitHub issue when a job fails, a data source stops, model inputs are blank, or accuracy against the closing odds falls by more than chance explains. The issue closes itself once the problem is gone. |
| **AI explanations** | Gemma, an open model that runs inside GitHub Actions, explains matches from their real data. A checker rejects any text with a number, club or claim that isn't in that data, and a fixed template takes its place. |
| **Betting picks** | A price is a pick when it beats Pinnacle's fair price. *Proven* picks are in the six leagues where that rule has evidence. All others are *Experimental* and never have a stake. No pick is forced. |
| **Quality** | CI runs the tests, lint, type checks, a Docker start, and scans for vulnerable packages and leaked secrets. It also checks what the scheduled jobs commit. No test uses the network. |

## How it fits together

```mermaid
flowchart LR
    S[Free data sources] --> J[Scheduled jobs<br/>GitHub Actions]
    J --> G[(Files in Git)]
    J --> M[(MLflow records<br/>Neon Postgres)]
    J --> I[Alerts<br/>GitHub issues]
    G --> A[This API<br/>Render]
    A --> B[gabox-api<br/>accounts, database]
    B --> W[Website]
```

The jobs calculate, Git stores, and the API only reads. It keeps working when MLflow or
a data source is down. The other two parts are
[gabox-api](https://github.com/Gaboxqc/gabox-api) and
[statpitch-frontend](https://github.com/Gaboxqc/statpitch-frontend).

| Job | When (UTC) |
|---|---|
| Refresh results: new results, scores, predictions | daily, 02:30 |
| Settle ledger: results of the picks | daily, 04:00 |
| Capture odds, then Flag card: prices and the day's picks | daily, 05:00 |
| Closing odds: prices near kickoff | every 30 minutes from 09:10 to 20:40 |
| Health check: alerts | daily, 14:20, and after a failed job |
| Refresh fixtures | Mondays, 04:00 |
| Retrain: train, compare, and go live if not worse | the 1st of the month, 03:00 |
| Write explanations | after a job that changes predictions |

GitHub often starts scheduled jobs hours late. That is why a
[Cloudflare timer](ops/odds-timer/README.md) is meant to start Closing odds, with
GitHub's schedule as the backup.

## How good it is

Log loss against the closing odds on the same matches. Lower is better, and 0 would be
as good as the market.

| | Matches | Gap to the closing odds |
|---|---|---|
| Previous model, five leagues, 2016/17 to 2023/24 | 8,920 | +0.0198 |
| **Current model, eight leagues, 2016/17 to 2023/24** | 13,677 | **+0.0104** |
| **Final test on 2024/25** | 2,692 | **+0.0115** (standard error 0.0024) |

- **The model adds nothing to the market's own probability.** Its fitted weight in a mix
  of the two is 0.000, so it chooses no picks.
- **One betting rule has evidence.** Prices that beat Pinnacle's fair price moved 0.51%
  in the bettor's favour by kickoff (t = 7.53, five seasons). Live prices come from other
  bookmakers than in that study, so the rule is still on trial and no profit is promised.
- **The live record has just started.** A fair verdict needs about 450 scored matches for
  the model and 1,000 settled picks for the rule. The numbers are at
  [`/performance`](https://statpitch-api.onrender.com/performance).
- **2025/26 is reserved** for one future test, and is neither trained on nor scored.

## Competitions

| | Predictions | Picks |
|---|---|---|
| Premier League, LaLiga, Bundesliga, Serie A, Ligue 1, Süper Lig | yes | Proven |
| Primeira Liga, Eredivisie | yes | Experimental |
| Champions, Europa and Conference League, DFB-Pokal | yes | Experimental |
| FA Cup, Copa del Rey, Coppa Italia, Coupe de France | when fixtures are published | none, and not scored |

The data starts in 1993/94: about 89,600 league matches, 6,900 cup matches and 1.27
million Club Elo ratings.

## Known gaps

- **Prices near kickoff.** Until the Cloudflare timer runs, most matches get none, and
  they can't be bought later. Cup picks need them to be compared with the closing price.
- **Four domestic cups** have no source of results this season, so their predictions are
  never scored.
- **The accuracy alert starts at 100 scored league matches.** It finds a broken model in
  weeks, but a small decline takes much longer.
- **Club Elo's API has been down since September 2026.** The leagues don't use it. The
  European model works with the ratings of 1 September.
- **Data licence.** football-data.co.uk is free for private use only. It needs
  permission or a paid source before StatPitch charges anyone.

Open problems are in the [issues](https://github.com/Gaboxqc/statpitch-ml-service/issues),
and what is left to build is in the [task list](docs/production/tasks.md).

## Run the API with Docker

```bash
docker compose up --build
```

Then open http://localhost:8001/docs. It needs only
[Docker](https://docs.docker.com/get-started/get-docker/), no Python and no keys.
Stop it with Ctrl+C. The data is copied into the image, so run the same command
again after `git pull`.

## Work on the code

Use Python 3.11, as CI does. On Windows:

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt && .venv/Scripts/python.exe -m pip install -e . --no-deps
```

On Linux and macOS, write `.venv/bin/python` instead of `.venv/Scripts/python.exe`.
`requirements.txt` holds exact versions and is generated: to add or update a package, edit
`requirements.in` and run the commands at its top.

Run the checks:

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m ruff check src tests scripts
.venv/Scripts/python.exe -m mypy
```

Train, and see how it compares with the closing odds
(about two minutes; `--dry-run` writes nothing):

```bash
.venv/Scripts/python.exe scripts/train.py --dry-run
```

Download the league archive again. Downloads are cached; `--dry-run` writes nothing and
`--force` ignores the cache:

```bash
.venv/Scripts/python.exe -m statpitch.data.football_data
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
    openfootball.py    Past cup seasons, with ET and shootout columns kept apart
    espn.py            European cups and DFB-Pokal: matches, 90-minute results; no key
    saved_predictions.py  Predictions saved before kickoff
    scores.py          Log loss and Brier of each finished match, next to the odds
    performance.py     The totals behind GET /performance
    closing_odds.py    Prices saved within 3 hours of kickoff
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
    european.py        The separate model for the three European cups
    match_facts.py     The facts of a match that the AI model is given
    ai_writer.py       Asks Gemma for a text about each match
    explanation.py     Rejects a text that says more than the facts; the template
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
    model_health.py    What is wrong with the model: sources, clubs, inputs, accuracy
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
  live/explanations/   Gemma's texts, with the reason when one was rejected; likewise
models/live.json       Names the live model
ops/odds-timer/        The Cloudflare timer that starts the Closing odds job
decisions/             Why things are the way they are, one page each
docs/MODEL_CARD.md     What was measured, what failed, and what it means
docs/BUG_STORIES.md    Three real bugs: cause, impact, fix, with scripts to replay them
docs/DEPLOYMENT.md     Scheduled jobs, alerts, Render blueprint, and the free-tier limits
render.yaml            Free-plan blueprint; read-only, serving deps only
Dockerfile             The same API in a container, for a laptop and CI
.github/workflows/     CI and the scheduled jobs (docs/DEPLOYMENT.md)
tests/                 Offline; no test touches the network
```

## Traps in the data

- **Average closing odds start in 2019/20.** Before that, football-data.co.uk has only
  earlier prices, so the market comparison uses 2019/20 onward. Older seasons are still
  good for training. Pinnacle's own closing price goes back to 2012/13.
- **Nine files (2002/03 to 2004/05) have rows wider than their header.** Left alone, that
  silently costs about 3,200 matches. The extra fields are trimmed only when empty.
- **Club Elo rates only the top two tiers.** It answers other clubs with an empty file, not
  an error. Lower-tier cup clubs get a rating from the round they entered in.
- **The fair probability and the price you can get never share a column.** The first comes
  from the average odds, the second from the best odds. Mixing them invents an advantage.
- **Averages we rebuilt from single bookmakers stay apart from the published ones.** On
  2024/25 they run 0.038 higher.

## Documents

| | |
|---|---|
| [Model card](docs/MODEL_CARD.md) | What was measured, what failed, and what it means |
| [Bug stories](docs/BUG_STORIES.md) | Three real bugs: cause, impact, fix |
| [Decisions](decisions/) | Why MLflow has no server, why alerts are issues, and more |
| [Requirements](docs/production/requirements.md), [design](docs/production/design.md), [tasks](docs/production/tasks.md) | The production system, as approved |
| [Deployment](docs/DEPLOYMENT.md), [API reference](docs/API.md) | Partly older than December 2026. Where they say that staking is off or no pick is ever returned, this README is right |
| [`docs/01`](docs/01_Requirements.md) to [`05`](docs/05_Gaps_and_Plan.md) | The original plans, kept for history |
