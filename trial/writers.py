"""The template, and what an AI model is told. Trial only, not merged."""
from __future__ import annotations

WORDS = {
    "home_advantage": "playing at home",
    "goals": "the record of goals scored and conceded in past matches",
    "odds": "bookmakers' closing odds in past matches",
    "shots": "shots on target in past matches",
    "xg": "expected goals (xG) in past matches",
    "elo": "the Club Elo rating",
    "rest": "rest between matches",
}

RULES = """You explain football predictions to readers of a website, in plain English.

Write 2 or 3 sentences, at most 70 words, as one paragraph.
1. Say who the favourite is, or that there is no clear favourite, with the chances.
2. Give the reasons in the order listed, and say which club each one favours. If a \
reason favours the other club, say that too.

Use only the facts you are given:
- Copy numbers and club names exactly. Add no other number, club, player or place.
- Say nothing about injuries, form, tactics, history or style. You don't know them.
- The background numbers are optional. Never call them a reason.
- Never say that a club will win, and never give betting advice.

Reply with the paragraph only."""


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def sheet(f: dict) -> str:
    club = {"home": f["home"], "away": f["away"]}
    favourite = club.get(f["favourite"], "no clear favourite")
    lines = [
        f"Match: {f['home']} (at home) against {f['away']} (away), {f['competition']}",
        f"Favourite: {favourite}",
        f"Chances: {f['home']} win {f['home_win']}%, draw {f['draw']}%, "
        f"{f['away']} win {f['away_win']}%",
        f"Goals the model expects: {f['home']} {f['home_goals']}, {f['away']} {f['away_goals']}",
        "Reasons, strongest first:",
    ]
    lines += [
        f"{n}. {WORDS[r['signal']]}: favours {club[r['favours']]}"
        for n, r in enumerate(f["reasons"], 1)
    ]
    forms = [
        f"{club[side]} scored {f[side + '_form']['scored']} and conceded "
        f"{f[side + '_form']['conceded']}"
        for side in ("home", "away") if f[side + "_form"]
    ]
    if forms:
        lines.append("Background, goals per match in the last 10 matches: " + "; ".join(forms))
    return "\n".join(lines)


def template(f: dict) -> str:
    club = {"home": f["home"], "away": f["away"]}
    if f["favourite"] == "neither":
        text = [
            f"The model sees no clear favourite: {f['home_win']}% for {f['home']}, "
            f"{f['away_win']}% for {f['away']} and {f['draw']}% for a draw."
        ]
    else:
        other = "away" if f["favourite"] == "home" else "home"
        text = [
            f"The model makes {club[f['favourite']]} the favourite: "
            f"{f[f['favourite'] + '_win']}% to win, against {f[other + '_win']}% for "
            f"{club[other]} and {f['draw']}% for a draw."
        ]
    sides = list(dict.fromkeys(r["favours"] for r in f["reasons"]))
    for n, side in enumerate(sides):
        mine = _listed([WORDS[r["signal"]] for r in f["reasons"] if r["favours"] == side])
        if n == 0:
            text.append(f"What helps {club[side]} most: {mine}." if len(sides) > 1
                        or len(f["reasons"]) > 1 else f"What helps {club[side]}: {mine}.")
        else:
            text.append(f"In favour of {club[side]}: {mine}.")
    return " ".join(text)
