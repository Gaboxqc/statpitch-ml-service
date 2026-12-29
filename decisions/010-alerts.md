# Alerts are GitHub issues that close themselves

**Date:** 2026-12-29. **Decided by:** Gabox.

**Decision:** A "Health check" job opens one GitHub issue per problem, updates it while the problem lasts, and closes it once a check sees that it is gone. It runs after every failed job and once a day.

**Why:** Results stopped for over three months and the website's daily update failed 78 times, and nobody was told. Gabox works alone, so an open issue should always mean that something is broken now.

**Cost:** The repository is public, so everyone can read these issues. The job also receives the MLflow connection string, to compare the live model with `live.json`. And it can't report its own death.
