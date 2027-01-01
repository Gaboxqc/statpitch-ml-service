# StatPitch: tasks for the production ML system

**Status:** approved by Gabox, 2026-12-24. Follows `requirements.md` and `design.md`.

**For every task:** I explain my plan and wait for your OK, build on its own branch with tests, show the real output of tests, type checks and lint, review my own diff, and wait for your approval to merge. "Done when" is on top of that.

## Will it fit in January?

Not all of it. There are 28 tasks, and each one needs you twice: once for the plan and once for the result.

- **January target:** tasks 1 to 20, plus 22 and 23. At two to three weeks, that is one to two tasks every day.
- **Slips first:** the Conference League (21), written explanations (24 to 26), Docker (27).
- Task 28 needs no code, so it can be done any day before your interviews.

## What I need from you

| What | Needed for |
|---|---|
| `API_BASE_URL` and `API_MASTER_KEY` in the gabox-api Actions secrets, and the daily sync switched back on | Task 1 |
| `STATPITCH_ODDS_API_KEY` in the statpitch-ml-service Actions secrets | Task 6 |
| A free Cloudflare account, and a GitHub token limited to that repo's Actions | Task 6 |
| A free Neon project, with its connection string saved as the Actions secret `MLFLOW_TRACKING_URI` | Task 7 |
| Your yes before the production database changes | Task 14 |

Never paste a key or connection string in the chat.

## A. Repair, setup and CI

- [x] **1. Settle picks again** (gabox-api, [PR 51](https://github.com/Gaboxqc/gabox-api/pull/51)). Ask ESPN for results by month instead of by date range.
  *Done when* a live run returns finished matches for all 8 leagues, and tests cover a window that crosses two months or two years.
- [x] **2. Pin versions** (ML repo and gabox-api). The website already does this.
  *Done when* two clean installs give identical versions and CI installs from the pinned list.
- [x] **3. Type checks in CI** (ML repo and gabox-api). The ML repo has 43 type errors today; gabox-api hasn't been measured.
  *Done when* the check passes in CI with no blanket ignores, and a deliberate type error fails it.
- [x] **4. Dependency and secret scans** (all three repos). Adds `pip-audit`, `npm audit` and `gitleaks`. The website already has 28 known vulnerable packages, 7 of them among those it needs to run or build.
  *Done when* all three pass, and a planted fake key and a known-vulnerable package each fail CI on a test branch.
- [x] **5. Test what the scheduled jobs commit** ([PR 64](https://github.com/Gaboxqc/statpitch-ml-service/pull/64)). Their commits didn't start CI, which is how `main` broke on 24 December.
  *Done when* CI runs by itself after a scheduled job has pushed.
- [ ] **6. Save odds close to kickoff** (ML repo). The free timer starts the odds job.
  *Done when*, for three match days in a row, every match Pinnacle priced has a price saved within 3 hours of kickoff, and credit use is on course for under 500 a month.

Task 6 comes early because a missed price can't be recovered later, and the proof depends on those prices.

## B. MLflow (R1)

- [x] **7. Log training runs to MLflow** ([PR 67](https://github.com/Gaboxqc/statpitch-ml-service/pull/67)).
  *Done when* one real training run shows its settings, data checksums, code version, log loss, Brier score, calibration error and gap to closing odds in Neon.
- [x] **8. Move the 8 versions trained before task 7** ([PR 69](https://github.com/Gaboxqc/statpitch-ml-service/pull/69)).
  *Done when* a script confirms every number matches `registry.json`, and exactly one version is marked live.
- [x] **9. Promote through MLflow** ([PR 71](https://github.com/Gaboxqc/statpitch-ml-service/pull/71)). Promotion moves the live marker and writes `models/live.json`.
  Approved with the plan: new models are named `statpitch-...`, and a "Promote a model" job goes back to an earlier one.
  *Done when* tests show a worse model is refused with its reason recorded, and daily predictions still run with Neon unreachable.
- [x] **10. Remove the old registry** ([PR 73](https://github.com/Gaboxqc/statpitch-ml-service/pull/73)). Each new model carries its own record as `training.json`.
  *Done when* nothing refers to it and a full retrain finishes on GitHub.

## C. First complete feature: scored predictions (R2)

- [x] **11. Save every prediction before kickoff** ([PR 75](https://github.com/Gaboxqc/statpitch-ml-service/pull/75)).
  *Done when* tests reject a prediction made after kickoff and any edit to an old row.
- [x] **12. Score finished matches** ([PR 77](https://github.com/Gaboxqc/statpitch-ml-service/pull/77)). Log loss and Brier score, next to the closing odds.
  *Done when* a finished match is scored within 48 hours of its result, and a hand-calculated example matches.
- [x] **13. API: `GET /performance`** (ML repo).
  *Done when* it returns totals by competition and model version, says when there are too few matches, and rejects bad input.
- [x] **14. Database and API** (gabox-api, [PR 57](https://github.com/Gaboxqc/gabox-api/pull/57)). New `statpitch_performance` table, filled by the daily sync, with a public totals route.
  *Done when* the change applies and reverses cleanly on a test database, and tests show the public route never returns individual picks.
- [x] **15. Website: public track record** ([PR 47](https://github.com/Gaboxqc/statpitch-frontend/pull/47)).
  *Done when* a logged-out visitor sees the totals, and the loading, empty and error states each have a test.

## D. Picks and European cups (R3, R4)

- [x] **16. Label and record every pick** (ML repo). Proven or Experimental, with no stake on Experimental.
  *Done when* tests show the two are never added together, picks outside the top 3 are recorded, and old rows are marked `legacy`.
- [x] **17. Show the labels** (gabox-api and website).
  *Done when* an Experimental pick appears with its label and no stake, and a day without picks says "no bet today".
- [ ] **18. Champions League, Europa League and German cup fixtures and results** from ESPN.
  The Champions League returns on 19 January and the Europa League on 21 January, so this has a real deadline.
  *Done when* those matches appear on the site, unknown clubs are listed instead of guessed, and a broken ESPN reply publishes nothing wrong.
- [x] **19. European model.**
  *Done when* it is compared with today's Elo formula on past seasons without using 2025/26. It goes live only if it is at least as good; otherwise the formula stays and the task still counts as done.
- [ ] **20. Champions and Europa League picks**, and the German cup (added by Gabox on 2026-12-29).
  *Done when* a match with a Pinnacle price is assessed, any pick is Experimental, and it settles against the last price before kickoff.
- [ ] **21. Conference League.** Repeats tasks 18 to 20 for the third cup.
  *Done when* its matches, predictions and picks appear. If Pinnacle doesn't price it, the site says so.

## E. Alerts (R5)

- [x] **22. Broken-job alerts** ([PR 92](https://github.com/Gaboxqc/statpitch-ml-service/pull/92)). Missing results, failed or silent jobs, missing keys.
  *Done when* triggering each one on purpose opens one GitHub issue, and a second run updates that issue.
- [x] **23. Model alerts** ([PR 98](https://github.com/Gaboxqc/statpitch-ml-service/pull/98)). Emptier inputs than in training, sources that stopped, and accuracy that drops by more than chance explains.
  *Done when* both fire on a planted problem, and neither fires when replayed on a past normal season.

## F. Written explanations (R6)

- [x] **24. Pick the AI model.** Gemma 4 E4B, chosen by Gabox over a template. Two other models contradicted the facts and were out before the reading ([decision 008](../../decisions/008-explanations-in-actions.md)).
  *Done when* you have read 20 samples from each, seen the running times, and chosen one, or decided the template is good enough.
- [x] **25. Invented-facts checker and template.** It allows only known words, so it also catches a reason given to the wrong club. Of 100 new texts by Gemma, 99 pass and none of them is wrong ([decision 008](../../decisions/008-explanations-in-actions.md)).
  *Done when* at least 50 invented numbers and club names are all caught, and real texts pass.
- [x] **26. Publish the explanations** ([PR 113](https://github.com/Gaboxqc/statpitch-ml-service/pull/113), gabox-api PR 62, website PR 52).
  *Done when* a match page shows the text, and shows the template when the AI model is switched off.

## G. Finish (R7)

- [x] **27. Docker for the ML API** ([PR 115](https://github.com/Gaboxqc/statpitch-ml-service/pull/115)). Render keeps its own setup ([decision 011](../../decisions/011-docker.md)).
  *Done when* one command starts it and CI checks that `/health` answers.
- [ ] **28. Three bug write-ups** for interviews: cause, impact, fix.
  *Done when* each links to its commit or data, and you can explain it without notes.
