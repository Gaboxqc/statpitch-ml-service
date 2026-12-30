# StatPitch: design for the production ML system

**Status:** approved by Gabox, 2026-12-24. Implements `requirements.md` (R1 to R7).

## 1. What exists and what changes

```
Data sources ──> ML repo: scheduled jobs ──> files in Git ──> ML API (Render)
                      │                                            │
                      └──> MLflow records (Neon)  NEW              v
                                               gabox-api (Vercel + Postgres)
                                                                   │
                                                                   v
                                                         Website (Vercel)
```

The shape stays the same: jobs calculate, Git stores, the APIs only read. New parts are MLflow, prediction scoring, a European model, a health check and written explanations.

## 2. Problems found while designing

These are live today and come first in `tasks.md`.

| Problem | Evidence | Fix |
|---|---|---|
| The website's daily update has never worked on schedule | All 78 runs failed because `API_BASE_URL` and `API_MASTER_KEY` aren't set. GitHub switched the job off after 4 November. | Add both secrets, switch it back on |
| Results can't be fetched to settle picks on the site | ESPN now answers "400" to the date ranges `scores_service.py` sends. Single days and whole months still work. | Ask by month, then filter |
| The site only syncs 8 leagues | `statpitch_competitions` lists no cups | Add cups as they become ready |
| Scheduled jobs run late or not at all | The 05:00 odds job ran at 12:05. A job set for every 2 hours ran about 3 times today. | Decision D4 |

## 3. Decisions

### D1. Where MLflow records live (R1)
| | A. Neon database, no server | B. MLflow server on Render + Neon |
|---|---|---|
| For | Nothing to keep running; tested locally on Postgres | A web page anyone can open |
| Against | The MLflow screen runs on your computer | About 460 MB of 512 MB used; needs a login |

**Pick: A** (already chosen by Gabox).

### D2. How jobs know which model is live (R1)
| | A. Ask MLflow every time | B. A small `models/live.json` written at promotion |
|---|---|---|
| For | One source of truth | Daily jobs work when MLflow is down |
| Against | A Neon outage stops predictions | Two places could disagree |

**Pick: B.** MLflow decides and `live.json` is a copy. The health check compares them. Model files stay in GitHub Releases.

### D3. Where saved predictions and scores live (R2)
| | A. Files in Git, only ever added to | B. Tables in Postgres |
|---|---|---|
| For | The commit time shows the prediction came before kickoff | Easier to query |
| Against | The repo grows slowly | Rows can be edited without trace |

**Pick: A.** Proof is the point of the record. gabox-api keeps a copy for the website.

### D4. How time-sensitive jobs start (R2, R3)
Beating the closing price can only be measured with a price taken near kickoff.

| | A. GitHub schedule only | B. Free Cloudflare Worker timer that starts the GitHub job |
|---|---|---|
| For | Nothing new | Starts close to the right time |
| Against | Hours late, sometimes skipped | One more free account (5 timers allowed on the free plan) and one more token |

**Pick: B** for the odds job only. The GitHub schedule stays as a backup. *This is a new service, so it needs your approval.*

### D5. Cup fixtures and results (R4)
| | A. ESPN scoreboard | B. The Odds API |
|---|---|---|
| For | Free, no key, covers all three European cups and the domestic cups | Documented and supported |
| Against | Undocumented and can change, as it just did | Results cost credits and go back only 3 days |

**Pick: A for fixtures and results, B for prices.** ESPN data is checked on arrival, and a bad reply raises an alert. ESPN also has the 2025/26 matches that openfootball lacks.

### D6. The European model (R4)
| | A. One model for everything, plus Club Elo | B. A small separate model for European matches |
|---|---|---|
| For | One thing to maintain | Adding Elo already helped European matches |
| Against | Adding Elo made league predictions slightly worse | Fewer matches to learn from |

**Pick: B.** It combines Club Elo with the project's own ratings. It goes live only if it does at least as well as today's Elo formula on past seasons. 2025/26 is not used to choose it.

*Corrected 2026-12-29:* the formula wasn't what listed European matches used. They got the league model, which is worse than the formula there. The European model replaces it, and so would the formula if it were better.

### D7. Who writes the explanations (R6)
| | A. Hosted free API (Groq) | B. Small open model run inside the GitHub job |
|---|---|---|
| For | Better writing, fast | No account, key or limit; it can't be withdrawn |
| Against | Published limit is about 100 requests a day; I couldn't confirm that free commercial use is allowed | Slower: roughly 30 minutes on the busiest day; plainer writing |

**Pick: B.** DagsHub showed how quickly a free service can disappear. The checker in section 6 is the same for both, so switching later is cheap. Model choice is tested before we commit to one.

### D8. Who can see the track record (R3)
Today the settled bets and results are for Pro accounts only.

| | A. Keep it Pro only | B. Totals public, individual picks Pro |
|---|---|---|
| For | More reason to upgrade | Visitors can check the proof before trusting it |
| Against | Nobody can verify the claim | Gives away a paid feature in part |

**Pick: B.**

## 4. Data model

**ML repo, new files** (`data/live/`)

| File | Fields |
|---|---|
| `predictions/YYYY-MM.jsonl` | fixture, competition, kickoff, saved at, model version, home/draw/away probabilities |
| `scores/YYYY-MM.jsonl` | fixture, competition, kickoff, model version, predicted at, scored at, score, result, log loss, Brier, closing probabilities, closing source, method that removed the margin, market log loss |
| `explanations/YYYY-MM.jsonl` | fixture, model version, written at, which AI model, question id, text, rejection reason (null when right). The template isn't stored: the API writes it from the current numbers |

- Rows are only added. The prediction that counts is the last one saved before kickoff.
- The last row of a match in `scores/` counts. A correction adds a row, and a row marked `withdrawn` takes the score back.
- `data/bet_ledger.jsonl` gains `evidence` (`proven` or `experimental`), `shown`, and (with task 20, for cups) `closing_captured_at`. Old rows are read as `legacy`, without editing them, and left out of both results.

**Gain over the closing price:** fair probability at the close over the one when picked, minus 1, both from the average price without the bookmaker's cut. Comparing best prices flatters the result, because the live best comes from more bookmakers.

**Closing price source:** football-data.co.uk for the leagues, as now. For cups, the last average price of all bookmakers saved within 3 hours of kickoff, because the gain above is defined on the average. If there is none, the pick settles without a closing-price result. *Corrected 2026-12-29 with Gabox's yes:* this said the last Pinnacle price, which contradicted the gain.

**gabox-api, additive migrations, each with the task that needs it**
- new table `statpitch_performance` (task 14): scope and key (the total, a competition or a model version), matches, model and market log loss, Brier, gap to the market, margin of error, minimum reached, updated at.
- new table `statpitch_pick_performance` (task 17): one row for Proven and one for Experimental, with the pick results from `/performance`. A table of its own because it holds other numbers than the one above.
- `statpitch_selection.evidence` and `.shown` (task 17) and `statpitch_fixture.explanation_text` and `.explanation_source` (task 26), all nullable
- `statpitch_settled_bet` allows two different picks on one match (task 17). Before, the second was never settled.

## 5. API contracts

All changes add fields or routes. Nothing existing is renamed or removed.

**ML API (Render)**
- `GET /performance?competition_id=&model_version=` returns the totals above, plus `minimum_reached: true|false`
- `/bets/today` and `/card/upcoming`: each pick gains `evidence`; experimental picks have `stake_fraction: 0`
- `/fixtures/upcoming`: gains `explanation_text` and `explanation_source`
- `/fixtures/upcoming`: `explanation` gains `reasons`, one list that compares the two clubs, from `data/processed/reasons.parquet`. The website draws only that; the older lists per club are measured from zero and mislead (fix before task 26)

**gabox-api (Vercel)**
- `GET /statpitch/performance`: public, totals only
- existing pick and fixture routes gain the same new fields, behind today's tier rules. The written explanation comes with the three chances it repeats: Pro, a match a free account has unlocked, and the Match of the Day. Never on a locked match (Gabox, 2026-12-29)
- `/statpitch/bets/today`: experimental picks come in a list of their own, `experimental`. `bets`, `count` and `total_exposure` stay about picks with a stake, so nobody takes one for a recommendation. `prices_checked` counts today's outcomes with a real bookmaker price.
- `/statpitch/stats` and `/statpitch/ledger`: a fourth series, `experimental`, with the settled Experimental picks that were shown. Never added to `rule`.

**Website**
- Track Record: public totals, with Proven and Experimental shown separately
- Bets: a Proven or Experimental label on every pick, the Experimental ones in a section of their own without a stake, and "No bet today" when there is none
- Match page: the written explanation, shown as plain text, with "Written by AI from the model's numbers." under a text by the AI model

## 6. Main flows

**Training:** fetch results → train → compare with the live model → log to MLflow → if not worse, publish the file, push `live.json`, then move the `live` marker. If MLflow can't be reached, the run fails and the current model stays. The marker moves last, so a failed upload or push never leaves MLflow naming a model the site doesn't use. If moving it fails, the next training stops until the "Promote a model" job repairs it.

**Picks:** save prices → apply the Pinnacle rule to every competition → label each pick → save all, show the best 3 → settle against the closing price.
**Credits (estimate):** 338 to 461 of 500 a month, replayed on real kickoff times of 16 competitions (April and September 2026 to January 2027): 156 to 226 for the daily check and 182 to 235 for prices near kickoff. The first estimate, 310, was too low. To stay inside the limit, over/under and handicap prices are no longer fetched. The rule doesn't use them, but the site's "best overall bet" would lose real prices for those markets.

**Explanations:** give the model only that match's facts → it writes 2 to 3 sentences → the checker compares the text with the facts → anything wrong means the template is used. This runs after every job that changes the predictions, for the matches of the next three days. The API checks each saved text again when it starts, because the chances change with every result: after one day, 9 of 13 matches had other whole percentages.
**The checker** (`models/explanation.py`) allows instead of forbidding. A text may contain the two clubs, their chances, the reasons in the facts and a short list of ordinary words; any other word or number rejects it. Each percentage must belong to the club or draw it stands with, the favourite must be right, and each reason must speak for the club the facts give it to. Comparing only numbers and club names, as first planned, would have let through 12 wrong texts of the trial.
**Limit of the checker:** it doesn't notice a fact that was left out, it doesn't judge "clear" or "slight" favourites, and it can't tell whether the facts are right. It also rejects a correct text with an unusual word. The word list fits this prompt and this AI model; a new one needs the list looked at again.

**Health check (daily, and after every failed job):** runs the R5 checks and opens, updates or closes one GitHub issue per problem ([decision 010](../../decisions/010-alerts.md)). The accuracy alert compares the last 400 scored league matches, from the first 100 on, with the validated gap. It opens above 3 standard errors, to avoid false alarms, and closes below 2, so that it does not open and close again and again.

## 7. Error cases

| What fails | What users see | What happens |
|---|---|---|
| Neon or MLflow down | Nothing changes | Training stops; alert |
| Odds key missing or credits used up | "No bet today" with the reason | Alert |
| ESPN changes or fails | Last known fixtures; results arrive late | Alert at the next check |
| Club name not recognised | The match is left out | Listed in the alert; never guessed |
| Explanation model fails | Template text | The job turns red, and the health check opens an issue. Also when most texts are rejected |
| Render asleep | The site shows its stored copy | Normal |

## 8. Access and security

| Risk | Protection |
|---|---|
| Neon connection string gives full access | Stored only as a GitHub Actions secret, in its own Neon project, separate from customer data |
| Timer token could be misused | Limited to this repo's Actions, with no access to code; expires and is renewed. It could still start or cancel jobs. |
| Secrets leaked in public logs or commits | Secret scan in CI; connection strings are masked. The repos are public. |
| Outside pull requests running with secrets | Secrets are never given to workflows from forks |
| Harmful text from ESPN or the LLM | Checked on arrival, length-limited, and shown as plain text, never HTML |
| Free users reading paid data | Tier checks stay in gabox-api, with a test for each new route |
| The ML API has no login or rate limit, so paid data can be read there directly | **Open question for you:** see below |
| Reselling odds | The Odds API forbids offering its data through your own API. Elite API keys must not return raw bookmaker prices before anyone pays for them. |

**Open question: protecting the ML API.** Anyone who finds the Render address can read every pick for free.
- **A. Leave it open** for now: no work, fine while everything is a free trial.
- **B. Require a shared key** between gabox-api and the ML API: a small change in both, but it breaks anyone using the ML API directly.

**Pick: B**, before the site charges anyone. It isn't needed for January.

## 9. Not verified yet

- MLflow against a real Neon project (tested on local Postgres only)
- How well a small model writes on GitHub's free machines
- Whether The Odds API lists Pinnacle for the Conference League on the free plan
- football-data.co.uk's terms for paid use
