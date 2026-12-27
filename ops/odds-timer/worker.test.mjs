import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { afterEach, test } from "node:test";

import worker from "./worker.mjs";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

function answerWith(status, body = null) {
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, ...options });
    return new Response(body, { status });
  };
  return calls;
}

test("starts the closing odds job on main, once", async () => {
  const calls = answerWith(204);
  await worker.scheduled({}, { GITHUB_TOKEN: "fake" });

  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, "POST");
  assert.equal(calls[0].headers.Authorization, "Bearer fake");
  assert.deepEqual(JSON.parse(calls[0].body), { ref: "main" });
});

test("the job it starts exists", async () => {
  const calls = answerWith(200, "{}");
  await worker.scheduled({}, { GITHUB_TOKEN: "fake" });

  const file = calls[0].url.match(/workflows\/(.+)\/dispatches$/)[1];
  assert.ok(existsSync(new URL(`../../.github/workflows/${file}`, import.meta.url)));
});

test("a refused start is reported as a failure, without the token", async () => {
  answerWith(401, "Bad credentials");
  await assert.rejects(worker.scheduled({}, { GITHUB_TOKEN: "fake" }), (error) => {
    assert.match(error.message, /401: Bad credentials/);
    assert.doesNotMatch(error.message, /fake/);
    return true;
  });
});
