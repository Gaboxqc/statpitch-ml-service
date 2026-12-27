// Starts the "Closing odds" job on GitHub. Runs on Cloudflare; see README.md.
// It decides nothing: the job works out which prices are needed.
const JOB =
  "https://api.github.com/repos/Gaboxqc/statpitch-ml-service/actions/workflows/closing-odds.yml/dispatches";

export default {
  async scheduled(_event, env) {
    const response = await fetch(JOB, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "odds-timer",
      },
      body: JSON.stringify({ ref: "main" }),
    });
    // Throwing marks the run as failed in Cloudflare's list of past runs.
    if (!response.ok) {
      throw new Error(`GitHub answered ${response.status}: ${await response.text()}`);
    }
  },
};
