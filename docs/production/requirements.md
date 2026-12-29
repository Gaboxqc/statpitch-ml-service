# StatPitch: requirements for the production ML system

**Status:** approved by Gabox, 2026-12-24.
**Scope:** this work only. The existing `docs/01_Requirements.md` still describes the product. Where the two differ, this document wins once approved.

## 1. Problem

StatPitch predicts football matches and is already deployed, but it can't yet show that it works:

- Live predictions are never scored after the match.
- When something breaks, nobody is told. Results stopped for over three months, and the odds key is missing from the scheduled jobs.
- The model is still less accurate than the bookmakers' closing odds (0.0115 worse in log loss on 2024/25).
- The one betting rule with evidence beat closing prices by about 0.5% over five past seasons, but it isn't running, because it needs Pinnacle prices.
- The Champions League and Europa League are offered on the site, but no match has ever appeared.

**Goal:** find picks people can earn money with, and prove it with a public record.

## 2. Users

| User | Needs |
|---|---|
| **Bettor** on a free account or trial | Picks with a real price, the evidence behind them, and a plain explanation |
| **Gabox**, owner and only operator | To know which model is live, whether it still works, and what broke |

There are no paying customers in this version.

## 3. User stories and acceptance criteria

### R1. Experiments and model versions (MLflow)
*As the owner, I can compare every training run and see which version is live.*

- [ ] Every training run records its settings, data checksums, code version, log loss, Brier score, calibration error and gap to the closing odds.
- [ ] Each trained model is a version in the MLflow registry, and exactly one is marked as live.
- [ ] All 9 versions in `models/registry.json` are moved over with their numbers unchanged. Only then is the old registry removed.
- [ ] A worse model is still refused automatically, with the reason recorded.
- [ ] With MLflow or its database unreachable, the API and the daily predictions still work.

### R2. Scoring live predictions
*As a bettor, I can see how past predictions did. As the owner, I can trust that record.*

- [ ] Each prediction is saved before kickoff and can't change afterwards.
- [ ] Within 48 hours of the result being published, it is scored with log loss and Brier score, next to the closing odds where they exist.
- [ ] The results are available from the API by competition and by model version, with the number of matches.
- [ ] Predictions made after kickoff are never counted.

### R3. Betting picks
*As a bettor, I only see a pick when there is a measured reason for it.*

- [ ] No pick is forced. A day with nothing qualifying says "no bet today".
- [ ] Any competition with live Pinnacle prices can produce picks.
- [ ] A pick is **Proven** only where the rule has at least two seasons of evidence, a positive average against closing prices, and t above 2. Today that is six leagues.
- [ ] Every other pick is labelled **Experimental** and shows no recommended stake.
- [ ] Every qualifying pick is recorded, not only the top 3 shown each day.
- [ ] Proven and Experimental results are never added together.
- [ ] The main success number is how much picks beat the closing price, shown with its margin of error. Profit is shown beside it.

### R4. European competitions
*As a bettor, I can see predictions and picks for the Champions, Europa and Conference Leagues.*

- [ ] All three show upcoming main-stage matches once their fixtures are published.
- [ ] They use a model chosen for European matches. It must do at least as well as today's Elo formula on past seasons, or the formula stays.
- [ ] Their picks start as Experimental.
- [ ] Champions League and Europa League ship first, then the Conference League.

### R5. Alerts
*As the owner, I hear about a problem before users do.*

A GitHub issue opens automatically when:

- [ ] a league match finished more than 3 days ago and its result is missing;
- [ ] a model input is emptier in live data than in training;
- [ ] a scheduled job fails, or a required key is missing;
- [ ] live accuracy against the closing odds gets worse by more than chance explains.

Also:

- [ ] A repeated problem updates its open issue instead of opening another.
- [ ] The issue closes itself once the problem is gone.
- [ ] A test triggers each alert on purpose. No alert changes the live model.

### R6. Explanations written by an LLM
*As a bettor, I can read why the model prefers an outcome.*

- [ ] English only, written once in a scheduled job and never when a page loads.
- [ ] The LLM receives only that match's stored data.
- [ ] Every number and club name in the text must match that data. If one doesn't, the text is discarded and a fixed template is used.
- [ ] A test set with at least 50 deliberately invented facts is 100% caught for numbers and club names.
- [ ] If the LLM is down or its free limit runs out, the page still shows the template.
- [ ] Texts never promise a win or a profit.

### R7. Engineering quality
- [ ] CI runs tests, linting, type checks, and dependency and secret scans, and also covers commits made by scheduled jobs.
- [ ] Dependency versions are pinned, so a training run can be repeated.
- [ ] One Docker command starts the API locally.
- [ ] Three short write-ups of real bugs (cause, impact, fix), each linked to its evidence.

## 4. Limits

- **$0 running cost.** Only free plans, with no card on file that could be charged.
- **No promise of profit** on the site or in explanations until R3 proves it.
- **2025/26 stays reserved** for one final model test, which needs Gabox's approval.
- The existing API stays compatible: fields can be added, not removed.

## 5. Out of scope

- Payments and new pricing plans
- Placing bets or connecting to bookmaker accounts
- In-play betting and player markets
- European qualifying rounds
- Automatic model rollback
- Languages other than English
- New competitions beyond the Conference League

## 6. Open risks

| Risk | Why it matters |
|---|---|
| **Time** | All of this is more than three weeks of work if each step waits for review. Order: R1, R2, R4 with R3, R5, R6, R7. The last items slip first. The CI checks in R7 come early, with project setup. |
| **Proof is slow** | About 1,000 picks are needed to confirm a 0.5% advantage (measured in task 16; the first estimate was 1,700). That is about three months even when every pick is recorded. |
| **Free odds limit** | The Odds API gives 500 credits a month. More competitions use more credits, so the design must budget them. |
| **Data licences** | Some free sources may not allow paid use. This must be settled before anyone is charged. |
| **MLflow hosting** | DagsHub closed new sign-ups on 2026-12-24. Free plans can change, so the records must be exportable and the host replaceable. |
