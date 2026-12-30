# Three bugs, and what they taught me

Three real bugs from StatPitch: what caused them, what they did, how they were fixed. Every number can be reproduced with the scripts in [`bug-stories/`](bug-stories/).

| Story | In one line |
|---|---|
| [1. The fix that was worse than the crash](#1-the-fix-that-was-worse-than-the-crash) | I replaced missing ratings with a default, and the errors turned into wrong predictions |
| [2. The filter that dropped 17% of the matches](#2-the-filter-that-dropped-17-of-the-matches) | Names that match nothing don't raise an error |
| [3. Luck was choosing the stakes](#3-luck-was-choosing-the-stakes) | A simulation too small for what it measured, hidden by a fixed seed |

Stories 1 and 2 are from the [first version](https://github.com/Gaboxqc/statpitch-international-ml-service), which predicted national teams during the 2026 World Cup. Story 3 is from this repo.

---

## 1. The fix that was worse than the crash

### In one minute
> During the 2026 World Cup, my prediction API returned a 500 error for World Cup teams. Their Elo rating was NaN, so I replaced NaN with the default, 1500. The errors stopped, but the predictions were now wrong, and nothing told me. The next morning I fixed the real cause: the source file already listed matches that hadn't been played. They had no score, and one missing score is enough to turn a rating into NaN. I dropped those matches before calculating anything. Later I replayed both versions. With my patch, the team listed first was the favourite in all 36 remaining group matches. Jordan had a 79% chance of beating Argentina. What I learned: a crash is honest. A default value in the wrong place hides the bug and keeps answering.

### Cause
1. The [public results file](https://github.com/martj42/international_results) includes scheduled matches, with an empty score.
2. The Elo loop read them as played. `NaN > NaN` is false, so the match counted as a draw, and the size of the update was NaN.
3. That made both teams' ratings NaN. Every one of the 48 World Cup teams still had a match to play, so all 48 were affected: exactly the teams people would ask about.

There was a clue in the data: [the file I had committed on 20 June](https://github.com/Gaboxqc/statpitch-international-ml-service/blob/d03e40a/data/team_stats.json) says that Argentina's last match was on 27 June.

### Fix, in the order it happened
| When (2026) | Commit | What it did |
|---|---|---|
| 20 June, 15:13 | [d03e40a](https://github.com/Gaboxqc/statpitch-international-ml-service/commit/d03e40a) | Replaced NaN in the API's answer. The error 500 stopped. |
| 20 June, 23:33 | [6af72b4](https://github.com/Gaboxqc/statpitch-international-ml-service/commit/6af72b4) | A new neural network crashed on NaN, so I replaced it in the model's input too. |
| 21 June, 05:22 | [dced08d](https://github.com/Gaboxqc/statpitch-international-ml-service/commit/dced08d) | **The real fix:** drop matches without a score, before anything else. |
| 21 June, 05:59 | [494e22c](https://github.com/Gaboxqc/statpitch-international-ml-service/commit/494e22c) | Rebuilt the ratings and models, and removed the patch. |

The second patch put 1500 into every empty input with "elo" in its name. Two of those aren't ratings: the *difference* between the teams, and the home team's *chance of winning*. The model saw a team that was 1,500 points stronger, always the one listed first.

### Impact
The 36 group matches still to play on 21 June, with the same models. Only the ratings differ:

| | With the 1500 patch | With real ratings |
|---|---|---|
| The team listed first is the favourite | 36 of 36 | 16 of 36 |
| The favourite won | 14 | 22 |
| Log loss (lower is better) | 1.775 | 0.792 |

### What I learned
- Ask where a NaN comes from before replacing it.
- A default is a claim about the data. If I can't defend the claim, it is better to leave the prediction out.
- This repo now has [that rule in writing](../AGENTS.md): "Unknown club or missing data: leave it out and report it. Never guess."

### Questions they may ask
- **Why did XGBoost not crash?** It accepts missing values. The neural network from scikit-learn doesn't, which is why the crash came back when I added it.
- **How would you have caught it earlier?** Three checks: no rating may be NaN, no played match may have a date in the future, and two equal teams on neutral ground must get about the same chance.
- **Is 14 against 22 significant?** Not on its own, 36 matches are few. "The first team is always the favourite" doesn't need statistics.
- **Did the training data have the problem too?** The file did. An unplayed match was even labelled as a draw. The models were trained on matches before 2022, so the main damage was in the ratings used for live predictions.

### Who did what
The commits are mine. The replay was done with Claude in December 2026.

---

## 2. The filter that dropped 17% of the matches

### In one minute
> My first version trained on a list of tournaments. Three names on that list didn't exist in the data. I had written "Copa America" without the accent, for example. The filter didn't complain, because in pandas a name that matches nothing is not an error, it is just zero rows. So the model learned nothing from the Copa América, the African Cup of Nations or the Gold Cup. When I corrected the names I also saw that some tournaments were missing from the list, mostly qualifiers. In total, 17% of the matches I wanted weren't there. What I learned: when a filter removes data, print what it removed.

### Cause
| On my list | In the data |
|---|---|
| Copa America | Copa América |
| Africa Cup of Nations | African Cup of Nations |
| CONCACAF Championship | Gold Cup (the old name matches nothing from 1994 on, where my data starts) |

The filter was `df['tournament'].isin(RELEVANT_TOURNAMENTS)`. It can't tell "no such matches" from "no such name". Two more tables, for how much each tournament counts, had the same three names and a silent default.

### Fix
The same commit as story 1, [dced08d](https://github.com/Gaboxqc/statpitch-international-ml-service/commit/dced08d): the right names in all three places, plus six tournaments that were never listed.

### Impact
| Why the matches were missing | Matches | Share of the full set |
|---|---|---|
| Wrong names | 1,320 | 5.4% |
| Tournaments never listed | 2,886 | 11.7% |
| **Together** | **4,206** | **17.1%** |

- Played matches went from 20,412 to 24,618, which is 20.6% more.
- Ratings moved most for teams from those tournaments: Panama by 104 points, Haiti by 75, Mexico by 67.
- **I didn't measure how much this alone improved the predictions.** The same commit also fixed the NaN bug, and the models changed too.

### What I learned
- Every name on the list must match at least one row. That check is one line, and it would have failed on the first day.
- Compare the number of rows before and after each filter.
- One fix per commit. Because I fixed two bugs in one, I can't separate their effects in the history.

### Questions they may ask
- **17% or 20%?** 17.1% of the full set was missing. The set grew by 20.6% after the fix. Same matches, different base.
- **Why not use every tournament?** The list is a choice: the World Cup, continental tournaments, qualifiers and friendlies. Everything else is still left out, about 5,300 matches since 1994. The bug was that the list didn't do what it said.
- **How would you prevent it now?** With a test that fails for a name that matches nothing, and an ID for each competition instead of its name.

### Who did what
The commits are mine. The exact counts come from the replay done with Claude in December 2026.

---

## 3. Luck was choosing the stakes

### In one minute
> StatPitch suggests how much to bet on a pick. To size the picks together, the code played out the matches 4,000 times with random results and kept the stakes that grew the bankroll most. The advantage on a pick is about 1%. The average of 4,000 random results is off by more than that. So luck decided which picks got a stake. Nobody saw it, because the seed was fixed and every run gave the same answer. When we changed only the seed, between 5 and 12 of 13 picks got a stake. The fix wasn't more draws. All the probabilities are known, so the average can be calculated exactly. What I learned: a fixed seed makes a result repeatable, not right.

### Cause
Take one pick at odds of 5.0 with a 20% chance. One bet returns +4 or −1, so its results spread by about 2 units (the standard deviation). The average of 4,000 results is then off by about 2 / √4,000 = **3%**. The advantage we wanted to see is **1%**.

### Impact
The 13 Proven picks of 28 December 2026, with 20 seeds:

| | Result |
|---|---|
| Picks with a stake | between 5 and 12, depending on the seed |
| Picks that got a stake with every seed | none |
| How often each pick got one | from 7 to 19 times out of 20 |

- Members' results only count picks with a stake, so luck also decided what was counted there.
- The public record wasn't affected, because it counts every pick.
- StatPitch had no paying customers at that time.

### Fix
[PR 84](https://github.com/Gaboxqc/statpitch-ml-service/pull/84), 29 December 2026:
- **Exact calculation.** Every possible result is weighted by its probability. A formula avoids listing millions of combinations, and a test compares it with the full list on a small set.
- **Two picks on one match** can't both win. The simulation let them.
- **The grade lowers the stake,** as the design said. The code only lowered the maximum.
- **A failed calculation gives a warning.** It used to look like a day without bets.

The total stake for that day went from 1.20% of the bankroll on 8 picks to 0.64% on 6. That includes the grade rule, so it isn't the effect of the random draws alone.

### What I learned
- Before trusting a simulation, compare its error with the size of the effect.
- Run it with several seeds. If the answer changes, it isn't an answer.
- Don't simulate what you can calculate.

### Questions they may ask
- **Why not a million draws?** We tried it. It took 2 seconds instead of 0.01, and one pick still came and went.
- **Does the fix make the picks more profitable?** No. It makes the stakes right for the prices we have. Whether the picks win is a different question, and it needs about 1,000 settled picks.
- **When is simulation the right tool?** When there are too many possible paths to calculate, like a whole knockout tournament. Here each match has three results.
- **What is the stake based on?** The Kelly criterion: the share of the bankroll that makes it grow fastest in the long run. StatPitch uses a quarter of it, to be careful.

### Who did what
Claude found the bug, measured it and wrote the fix, and the commits say so. I approved the plan and made one decision: the design and the code disagreed on how a grade lowers the stake, and I chose the design's rule, which risks less.

---

## How to reproduce the numbers
- Stories 1 and 2: [`bug-stories/replay_first_version.py`](bug-stories/replay_first_version.py), a few seconds.
- Story 3: [`bug-stories/replay_stakes.py`](bug-stories/replay_stakes.py), about 40 seconds.

The commands are at the top of each file. The replay of the first version gives the same match counts as the files committed in June 2026, and the same Elo for Argentina (2139.91). Its packages weren't pinned, so predicted percentages can differ slightly from that day.
