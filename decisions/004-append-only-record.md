# Live predictions are files in Git

**Date:** 2026-12-24. **Decided by:** Gabox.

**Decision:** Predictions, scores and picks are files that are only added to. gabox-api keeps a copy for the website.

**Why:** Git history shows that a prediction was made before kickoff.

**Cost:** The repo grows, and queries are harder than in a database.
