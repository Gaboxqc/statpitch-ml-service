"""What the AI model is asked, and how (R6, decision 008).

These are the words Gemma was tested with in tasks 24 and 25. The checker's word list
fits them, so a changed prompt or model needs a new test and a look at that list.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request

from statpitch.models.match_facts import WORDS, MatchFacts, Reason

#: Which model wrote a text. The file it runs from is pinned in write-explanations.yml.
WRITER = "gemma-4-E4B-it-qat-q4_0"

RULES = """You explain football predictions to readers of a website, in plain English.

Write 2 or 3 sentences, at most 70 words, as one paragraph.
1. Say who the favourite is, or that there is no clear favourite, with the chances of \
both clubs and of a draw.
2. Give every point in favour of each club, in the order listed. Keep the two clubs \
apart: a point for one club is never a point for the other.

Use only the facts you are given:
- Copy numbers and club names exactly. Add no other number, club, player or place.
- The odds and the goals record are about past matches, not about this one. Say that.
- Give no point that isn't in the lists.
- Say nothing about injuries, form, tactics, history or style. You don't know them.
- Never say that a club will win, and never give betting advice.

Reply with the paragraph only."""

#: Invented clubs, so that a name copied from here is easy to spot.
EXAMPLE = MatchFacts(
    fixture_id="example", competition="Example League", home="Redford", away="Bluehaven",
    home_win=27, draw=26, away_win=47, favourite="away", home_goals=1.1, away_goals=1.6,
    reasons=(
        Reason("odds", "away", 0.3), Reason("elo", "away", 0.2),
        Reason("home_advantage", "home", 0.1),
    ),
)
EXAMPLE_TEXT = (
    "Bluehaven are the favourites with a 47% chance to win, against 27% for Redford and 26% "
    "for a draw. Bookmakers' closing odds in past matches and the Club Elo rating both speak "
    "for Bluehaven. Redford have the advantage of playing at home."
)


def sheet(facts: MatchFacts) -> str:
    """The facts as the AI model reads them."""
    favourite = (
        "no clear favourite" if facts.favourite == "neither" else facts.club(facts.favourite)
    )
    lines = [
        f"Match: {facts.home} (at home) against {facts.away} (away), {facts.competition}",
        f"Favourite: {favourite}",
        f"Chances: {facts.home} win {facts.home_win}%, draw {facts.draw}%, "
        f"{facts.away} win {facts.away_win}%",
        f"Goals the model expects: {facts.home} {facts.home_goals}, "
        f"{facts.away} {facts.away_goals}",
    ]
    for side in dict.fromkeys(reason.favours for reason in facts.reasons):
        points = [WORDS[r.signal] for r in facts.reasons if r.favours == side]
        lines.append(
            f"In favour of {facts.club(side)}, strongest first: " + "; ".join(points)
        )
    return "\n".join(lines)


def messages(facts: MatchFacts) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": RULES},
        {"role": "user", "content": sheet(EXAMPLE)},
        {"role": "assistant", "content": EXAMPLE_TEXT},
        {"role": "user", "content": sheet(facts)},
    ]


def question_id(facts: MatchFacts) -> str:
    """The same for the same question to the same model.

    The model always answers a question the same way, so a rejected answer is not
    asked for again until the facts, the prompt or the model change.
    """
    question = json.dumps([WRITER, messages(facts)], ensure_ascii=False)
    return hashlib.sha256(question.encode()).hexdigest()[:16]


def ask(address: str, question: list[dict[str, str]], timeout: float = 300) -> str:
    """One answer from the llama.cpp server running beside this job."""
    body = {
        "messages": question, "temperature": 0, "seed": 1, "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{address}/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return str(json.load(answer)["choices"][0]["message"]["content"])
