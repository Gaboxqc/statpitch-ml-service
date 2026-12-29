# Alerts are GitHub issues that close themselves

**Date:** 2026-12-29. **Decided by:** Gabox.

**Decision:** A "Health check" job opens one GitHub issue per problem, updates it while the problem lasts, and closes it once a check sees that it is gone. It runs after every failed job and once a day.

**Why:** Results stopped for over three months and the website's daily update failed 78 times, and nobody was told. Gabox works alone, so an open issue should always mean that something is broken now.

**The model has alerts too (task 23).** A source stopped, a league club isn't recognised, inputs are blank, or the gap to the closing odds is larger than in training by more than chance.

- Sources are checked in the stored results, not in the model's inputs. Form and ratings keep their last values, so when expected goals stopped in August no input went blank.
- Accuracy is judged on the last 400 league matches, from the first 100 on. An issue opens above 3 standard errors and closes below 2. It never fired on six past seasons. It finds a broken model in weeks, and needs about 800 matches to notice that the gap has doubled.

**Cost:** The repository is public, so everyone can read these issues. The job also receives the MLflow connection string, to compare the live model with `live.json`. And it can't report its own death.
