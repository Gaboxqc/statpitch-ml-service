# Odds timer

A Cloudflare Worker that starts the [Closing odds](../../.github/workflows/closing-odds.yml) job every 30 minutes on match hours. Why: [decision 005](../../decisions/005-odds-timer.md).

## Set it up

1. **GitHub token:** a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for `statpitch-ml-service` only, with the permission *Actions: Read and write* and nothing else. When it expires, the timer stops.
2. **Worker:** in the [Cloudflare dashboard](https://dash.cloudflare.com), create a Worker named `odds-timer`, replace its code with `worker.mjs`, and deploy.
3. **Token:** in the Worker, *Settings > Variables and Secrets*, add `GITHUB_TOKEN` with type **Secret**.
4. **Schedule:** in the Worker, *Settings > Triggers > Cron Triggers*, add `10,40 9-20 * * *`. Times are UTC. It can take 15 minutes to start working.

## Check it

- Past runs of the timer: the Worker's *Cron Events* in Cloudflare.
- Jobs it started: the [Closing odds runs](https://github.com/Gaboxqc/statpitch-ml-service/actions/workflows/closing-odds.yml). They say "workflow_dispatch"; the backup says "schedule".
- Matches covered and credits used: `python scripts/report_closing_odds.py`

A change to `worker.mjs` here does nothing until it is pasted into Cloudflare again.
