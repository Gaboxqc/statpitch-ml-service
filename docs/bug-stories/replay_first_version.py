"""Replay stories 1 and 2 of docs/BUG_STORIES.md on StatPitch's first version.

    git clone https://github.com/Gaboxqc/statpitch-international-ml-service v1
    git clone https://github.com/martj42/international_results results
    git -C v1 checkout 6af72b4
    pip install pandas xgboost scikit-learn scipy joblib
    python replay_first_version.py v1 results

6af72b4 is the version that replaced every missing Elo with 1500. The first
version didn't pin its packages, so predicted percentages can differ a little
from June 2026. The match counts and ratings don't depend on package versions.
"""

import io
import json
import math
import subprocess
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# The match file as published on 21 June 2026, before the last group matches.
THAT_DAY = "860f29d"

# Both lists are copied from notebooks/01_Data_Collection.ipynb.
OLD_LIST = [
    "FIFA World Cup", "FIFA World Cup qualification", "Friendly", "UEFA Euro",
    "UEFA Euro qualification", "Copa America", "Africa Cup of Nations", "AFC Asian Cup",
    "CONCACAF Championship", "Confederations Cup", "UEFA Nations League",
]
FIXED_NAMES = ["Copa América", "African Cup of Nations", "Gold Cup"]
ADDED = [
    "Copa América qualification", "African Cup of Nations qualification",
    "AFC Asian Cup qualification", "Gold Cup qualification", "CONCACAF Nations League",
    "CONCACAF Nations League qualification",
]
NEW_LIST = OLD_LIST + FIXED_NAMES + ADDED

# Copied from notebooks/02_Feature_Engineering.ipynb.
K_FACTORS = {
    "FIFA World Cup": 60, "Confederations Cup": 50, "UEFA Euro": 50, "Copa América": 50,
    "African Cup of Nations": 40, "AFC Asian Cup": 40, "Gold Cup": 40,
    "CONCACAF Nations League": 40, "UEFA Euro qualification": 40,
    "FIFA World Cup qualification": 40, "Copa América qualification": 35,
    "African Cup of Nations qualification": 35, "AFC Asian Cup qualification": 35,
    "Gold Cup qualification": 35, "CONCACAF Nations League qualification": 35,
    "UEFA Nations League": 40, "Friendly": 20,
}


def matches_at(repo: str, commit: str) -> pd.DataFrame:
    text = subprocess.check_output(["git", "-C", repo, "show", f"{commit}:results.csv"])
    return pd.read_csv(io.BytesIO(text))


def goal_weight(diff: float) -> float:
    if diff <= 1:
        return 1.0
    return 1.5 if diff == 2 else (11 + diff) / 8


def elo(matches: pd.DataFrame) -> dict[str, float]:
    """The notebook's loop. A missing score makes both teams' rating NaN."""
    ratings: dict[str, float] = {}
    for m in matches.sort_values("date").itertuples():
        home, away = ratings.get(m.home_team, 1500), ratings.get(m.away_team, 1500)
        won, lost = m.home_score > m.away_score, m.home_score < m.away_score
        actual = 1.0 if won else 0.0 if lost else 0.5
        expected = 1 / (1 + 10 ** ((away - home) / 400))
        k = K_FACTORS.get(m.tournament, 30) * goal_weight(abs(m.home_score - m.away_score))
        ratings[m.home_team] = home + k * (actual - expected)
        ratings[m.away_team] = away + k * (expected - actual)
    return ratings


def main() -> None:
    v1, results = sys.argv[1], sys.argv[2]
    day = matches_at(results, THAT_DAY)
    day = day[day.date >= "1994-01-01"]
    old, new = day[day.tournament.isin(OLD_LIST)], day[day.tournament.isin(NEW_LIST)]
    old_played, new_played = old.dropna(subset="home_score"), new.dropna(subset="home_score")

    print("STORY 1: NaN")
    todo = old[old.home_score.isna()]
    broken = [t for t, r in elo(old).items() if math.isnan(r)]
    ratings = elo(old_played)
    print(f"  matches without a score: {len(todo)}, all from {set(todo.tournament)}")
    print(f"  teams with a NaN rating: {len(broken)}; without those matches: "
          f"{sum(math.isnan(r) for r in ratings.values())}")

    sys.path.insert(0, v1)
    import predictor

    saved = {t: s["elo"] for t, s in predictor.TEAM_STATS.items()}
    print(f"  NaN ratings in the committed team_stats.json: "
          f"{sum(math.isnan(e) for e in saved.values())}")
    row = predictor._build_features("Jordan", "Argentina", True)[0]
    print("  model input for Jordan v Argentina:",
          {c: float(x) for c, x in zip(predictor.FEATURE_COLS, row, strict=True) if "elo" in c})

    final = matches_at(results, "HEAD").merge(todo[["date", "home_team", "away_team"]])
    for name, source in (("1500 patch", saved), ("real ratings", ratings)):
        first = right = 0
        loss = 0.0
        for m in final.itertuples():
            for team in (m.home_team, m.away_team):
                predictor.TEAM_STATS[team]["elo"] = source[team]
            chances = predictor.predict(m.home_team, m.away_team)["match_result"]
            won, lost = m.home_score > m.away_score, m.home_score < m.away_score
            result = "home_win" if won else "away_win" if lost else "draw"
            favourite = max(chances, key=chances.get)
            first += favourite == "home_win"
            right += favourite == result
            loss -= math.log(chances[result]) / len(final)
            if (m.home_team, m.away_team) == ("Jordan", "Argentina"):
                print(f"  {name}: Jordan beats Argentina {chances['home_win']:.0%}")
        print(f"  {name}: first team is favourite in {first} of {len(final)}, "
              f"favourite right in {right}, log loss {loss:.3f}")

    print("STORY 2: tournament names")
    print("  names that match nothing:",
          [t for t in OLD_LIST if not (day.tournament == t).any()])
    names = int(new_played.tournament.isin(FIXED_NAMES).sum())
    added = int(new_played.tournament.isin(ADDED).sum())
    total = len(new_played)
    print(f"  played matches: {len(old_played)} -> {total}, +{total / len(old_played) - 1:.1%}")
    print(f"  missing through wrong names: {names} ({names / total:.1%})")
    print(f"  missing because never listed: {added} ({added / total:.1%})")
    print(f"  missing in total: {names + added} ({(names + added) / total:.1%})")
    fixed = elo(new_played)
    print(f"  Argentina: {ratings['Argentina']:.0f} -> {fixed['Argentina']:.0f}")
    cup = sorted(broken, key=lambda t: abs(fixed[t] - ratings[t]), reverse=True)
    print("  largest changes among World Cup teams:",
          json.dumps({t: round(fixed[t] - ratings[t]) for t in cup[:6]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
