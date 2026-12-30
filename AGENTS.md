# Working on StatPitch

Read first: `docs/production/requirements.md`, `design.md`, `tasks.md`, then `decisions/`.

Three repos: **statpitch-ml-service** (model, jobs, ML API on Render), **gabox-api** (accounts, tiers, Postgres, on Vercel) and **statpitch-frontend** (website, on Vercel). gabox-api also serves Gabox's other apps, so touch only `api/statpitch` and its tests unless the task says otherwise.

## Commands

| Repo | Install | Check |
|---|---|---|
| ML (Python 3.11) | `pip install -r requirements.txt && pip install -e . --no-deps` | `ruff check src tests scripts` · `mypy` · `pytest` · `node --test ops/odds-timer/worker.test.mjs` |
| gabox-api (Python 3.12) | `uv sync --locked --extra dev` | `uv run ruff check .` · `uv run black --check api tests main.py` · `uv run mypy` · `uv run pytest -q` |
| Website (Node 22) | `npm ci` | `npm run format:check`, `lint`, `typecheck`, `test`, `build` |

CI also scans all three repos for vulnerable packages and leaked secrets (the `security` job in `ci.yml`). A vulnerable package gets updated. If no fix exists and it can't affect us, skip that one flaw by ID with the reason beside it.

ML package versions: edit `requirements.in`, then regenerate the lists with the commands at its top. Never edit `requirements*.txt` by hand.

Run the ML API: `STATPITCH_READ_ONLY=1 uvicorn statpitch.serving.app:app`, or `docker compose up --build` for port 8001. Run gabox-api: `uvicorn main:app --reload`.

## How we work

- One task from `tasks.md` at a time: explore, plan, **wait for OK**, build on a branch with tests, verify, review the diff, explain, **wait for OK**, merge, tick the task.
- Show real command output. Say what you couldn't run.
- If the code and the documents disagree, stop and ask which is right.
- API changes only add fields. Merge in this order: ML API, gabox-api, website.
- Tests never use the network. Fake every outside service.
- Explain the *why* in comments and commit messages.
- Unknown club or missing data: leave it out and report it. Never guess.

## Never

- Commit or print a key, token or connection string. If one gets out, replace it at the provider first; deleting the commit isn't enough.
- Weaken, skip or delete a test to make it pass.
- Edit or delete rows in the bet ledger or the saved predictions.
- Score or tune on season 2025/26 without Gabox's yes. It is the one final test.
- Force a daily pick, or show a stake on an Experimental one.
- Claim that the model beats the closing odds or that users will profit.
- Add a dependency, service or feature that isn't in an approved document.
- Add anything that costs money or needs a card on file.
- Change the production database without Gabox's yes. Check `DATABASE_URL` before `alembic upgrade`.
- Merge without approval. Merging to `main` can put the change live.
