# ESPN for cup fixtures and results

**Date:** 2026-12-24. **Decided by:** Gabox.

**Decision:** ESPN's scoreboard supplies European fixtures and results. The Odds API supplies prices.

**Why:** It is free, needs no key and covers all three cups.

**Cost:** It is undocumented and has already changed once, so replies are checked and failures raise an alert.

**Added 2026-12-29 by Gabox:** the German cup (DFB-Pokal) as well. ESPN's score includes extra time, so cup matches are scored on the goals of the first 90 minutes. ESPN refuses our usual User-Agent, so requests to it use a shorter one that still names the project.
