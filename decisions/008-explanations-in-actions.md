# Explanations come from an open model in GitHub Actions

**Date:** 2026-12-24. **Decided by:** Gabox.

**Decision:** A small open model writes them in a scheduled job. A checker rejects any text that says something the match data doesn't, and a template takes over.

**Why:** No account or limit that can be withdrawn, and no cost.

**Cost:** Plainer writing than a large hosted model.

**Result, 2026-12-29 (task 24): Gemma 4 E4B writes them.** Decided by Gabox after a blind reading of 20 matches: 20 to 0 against a fixed template.

Three models wrote 100 texts each about the same coming matches, on GitHub's free machine ([run](https://github.com/Gaboxqc/statpitch-ml-service/actions/runs/52613730633)). The limits were set before the test.

| Model | Contradicts the facts (limit 0) | Number or club not in the facts (limit 10) | 42 matches, our busiest day (limit 30 min) |
|---|---|---|---|
| **Gemma 4 E4B** (Google, 5.2 GB) | 0 | 0 | 6 min |
| Granite 4.2 3B (IBM) | 14 | 6 | 6 min |
| MiniCPM5-2B (OpenBMB) | 3 | 6 | 2 min |

- **What the test can't show:** 100 clean texts leave room for an error rate of up to about 3%.
- **Known weaknesses of Gemma:** it left out the main reason once, gave only one of the three chances in 21 texts, and mixes "favor" with "favourite".
- **The facts decide the quality.** Every contradiction Gemma made in practice went away once the reasons were grouped by club. `models/match_facts.py` builds those facts.
- **Pinned for the test:** llama.cpp b13800 and `google/gemma-4-E4B-it-qat-q4_0-gguf` at revision `4b4a2c1d584be7264f87aac328a1bc739ce81b6c`, both checked by checksum. Both are free to use commercially.

**The checker, 2026-12-29 (task 25): it allows known words instead of looking for wrong ones.** Decided by Gabox.

| | A. Compare numbers and club names | B. Allow only known words, and check who each chance and reason belongs to |
|---|---|---|
| For | Few rules; works with any AI model or prompt | Catches every other name and claim, and a reason given to the wrong club |
| Against | Lets through 12 wrong texts of the trial, in which all numbers and clubs were right | Also rejects a correct text with an unusual word; fits this prompt and model only |

**Pick: B.** A dull but true text costs little, a false one costs trust.

**Test:** the rules were written after reading Gemma's first 110 texts, so Gemma wrote 100 more about other matches ([run](https://github.com/Gaboxqc/statpitch-ml-service/actions/runs/52624228263)). The limits, set before: no wrong text passes, and at most 5 correct ones are rejected. Result: none and 1. All 100 texts were right.

**Publishing, 2026-12-30 (task 26): a text is judged when it is shown, not when it is written.** The API checks every saved text against today's numbers and falls back to the template, so an outdated text needs no clean-up, and a stricter checker also works on old texts. The template is never stored. Gemma and llama.cpp run in a job whose token can't write; a second job checks the texts and saves them.

**Who reads them, decided by Gabox on 2026-12-29:** everyone who sees the three chances, so also a free account on a match it unlocked. The requirements promised that and the design said Pro only.
