# MLflow replaces the registry, stored on Neon

**Date:** 2026-12-24. **Decided by:** Gabox.

**Decision:** MLflow writes straight to a free Neon Postgres database, with no server. It replaces `models/registry.json`. A small `models/live.json` tells the daily jobs which model is live.

**Why:** DagsHub closed sign-ups, and an MLflow server barely fits in Render's free memory (about 460 of 512 MB).

**Cost:** The MLflow screen runs on your own computer. `live.json` can drift from MLflow, so the health check compares them.
