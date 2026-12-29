# A separate European model

**Date:** 2026-12-24. **Decided by:** Gabox.

**Decision:** European matches get a small model that combines Club Elo with our own ratings. It goes live only if it is at least as good as today's Elo formula.

**Why:** Adding Elo helped European matches (log loss 0.9676 to 0.9641) but hurt the leagues (0.9835 to 0.9846).

**Cost:** Fewer matches to learn from, and a second model to maintain.

**Correction, 2026-12-29:** Listed European matches were never predicted by the Elo formula, but by the league model. Only `/predict` for an unlisted pairing used the formula. The rule stays, with one addition approved by Gabox: if the formula is better, it replaces the league model there. The result is in `docs/MODEL_CARD.md`, section 15.
