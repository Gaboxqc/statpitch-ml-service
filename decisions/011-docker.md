# Docker runs the API locally and in CI, not on Render

**Date:** 2026-12-30. **Decided by:** Gabox.

**Decision:** `docker compose up --build` starts the prediction API. CI runs it on every pull request and on `main`. Render keeps building from `render.yaml`.

**Why:** The documents ask for one command that starts the API locally. Moving Render would change production and use an unknown share of its 500 free build minutes a month.

**Cost:** Production isn't the image that CI tests. A test keeps the Python version, the package list and the start command the same in both, but the operating system can differ. Its packages aren't scanned either: `pip-audit` covers only the Python ones.

**The data is copied into the image,** as Render does with each deploy. After `git pull`, the same command builds a new one in seconds.

**The check reads the answer of `/health`, not only its status.** In a trial, `/health` still answered 200 and "ok" without the club ratings, and even `ready: true` without the predictions. Render and gabox-api use that route, so it stays as it is. With this check, CI failed on a test branch each time one thing was taken away: [the club ratings](https://github.com/Gaboxqc/statpitch-ml-service/actions/runs/52659070330), [the predictions](https://github.com/Gaboxqc/statpitch-ml-service/actions/runs/52659441518) and [a Python package](https://github.com/Gaboxqc/statpitch-ml-service/actions/runs/52659805777).
