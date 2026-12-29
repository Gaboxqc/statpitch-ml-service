"""Check a written explanation against its facts, or write a plain one (R6, decision 008).

An AI model writes the text and can invent things. `problems` says what is wrong with
its text. If anything is, the reader gets `template` instead.

Why a list of allowed words
===========================

Comparing the numbers and club names with the facts isn't enough. In the trial of task
24, twelve wrong texts had only correct ones: they gave a reason to the wrong club. And
a search for wrong names always misses one, such as a nickname or a player.

So it works the other way round. A text may use the two clubs, their chances, the named
reasons and the short list `ALLOWED`. Any other word or number rejects it, invented or
not. That throws away some correct texts, which costs little: the template is dull but
true.

What it can't see: a fact that was left out, whether "clear" or "slight" fits a
favourite, and whether the facts themselves are right.
"""

from __future__ import annotations

import re
import unicodedata

from statpitch.models.match_facts import WORDS, MatchFacts, Side

#: What the AI model needs besides clubs, numbers and reasons. Before adding a word,
#: think of the false sentences it makes possible. "No", "against" and "favourite" are
#: allowed only in the forms checked below.
ALLOWED = frozenset((
    "a", "advantage", "all", "also", "an", "and", "are", "at", "both", "by", "chance",
    "chances", "clear", "comes", "compared", "draw", "edge", "favor", "favors", "favour",
    "favours", "for", "from", "has", "have", "having", "highest", "in", "is", "it", "its",
    "makes", "model", "noted", "of", "on", "only", "point", "points", "sees", "slight",
    "speak", "speaks", "support", "supports", "that", "the", "their", "there", "to",
    "while", "with",
))

#: The prompt asks for at most 70 words.
MAX_LENGTH = 600

# Stand-ins for the clubs and reasons. No text can contain them, because `problems`
# refuses characters that can't be printed.
_HOME, _AWAY = "\ue000", "\ue001"
_CLUB = f"[{_HOME}{_AWAY}]"
_CLUB_OF: dict[Side, str] = {"home": _HOME, "away": _AWAY}
_REASON_OF = {signal: chr(0xE010 + i) for i, signal in enumerate(WORDS)}
_REASON = f"[{''.join(_REASON_OF.values())}]"

_PERCENT = re.compile(r"(?<![\w.,])([0-9]{1,3})%(?!\w)")
_TO_WIN = r"(?: to win| of winning)"
#: "19% for Sunderland", "a 23% chance of a draw"
_BELONGS_TO_NEXT = re.compile(rf"(?: chance)?{_TO_WIN}? (?:for|of) (?:a |the )?({_CLUB}|draw)")
_FAVOURITE = re.compile(
    rf"({_CLUB}) (?:are|is) the (?:clear |slight )?favourites?"
    rf"|the model makes ({_CLUB}) the favourite"
)
_NO_FAVOURITE = "no clear favourite"
#: Words that say something speaks for a club, so the sentence has to name what.
_LEANS = re.compile(r"\b(?:favou?rs?|advantage|points?|speaks?|supports?)\b")

_PLURAL = frozenset(("odds", "shots", "xg"))


def problems(text: str, facts: MatchFacts) -> list[str]:
    """What in the text doesn't match the facts. Empty means it may be shown."""
    text = _plain(text.strip())
    if not text.isprintable():
        return ["has hidden characters or more than one paragraph"]
    if len(text) > MAX_LENGTH:
        return [f"is longer than {MAX_LENGTH} characters"]
    if not text.endswith("."):
        return ["is empty or unfinished"]

    marked = _mark(text, facts)
    found = [f"unknown word or number: {word}" for word in _unknown(marked)]
    if not _PERCENT.search(marked):
        found.append("gives no chances")
    # The clubs are stand-ins by now, so the full stop of "1. FC Köln" is gone.
    for sentence in re.split(r"[.;]", marked):
        found += _uncheckable(sentence)
        found += _wrong_chances(sentence, facts)
        found += _wrong_favourite(sentence, facts)
        found += _wrong_reasons(sentence, facts)
    return found


def _plain(text: str) -> str:
    """One spelling per letter and apostrophe, so that equal names compare equal."""
    return unicodedata.normalize("NFC", text).replace("’", "'").replace("‘", "'")


def _mark(text: str, facts: MatchFacts) -> str:
    """The text in lower case, with stand-ins for the clubs and the reasons.

    A club counts only when it is spelled as in the facts, capitals included. The
    longer name goes first, in case it contains the other.
    """
    names = {side: _plain(facts.club(side)) for side in _CLUB_OF}
    for side in sorted(names, key=lambda s: -len(names[s])):
        text = re.sub(rf"(?<!\w){re.escape(names[side])}(?!\w)", _CLUB_OF[side], text)
    text = text.lower()
    for signal, words in WORDS.items():
        phrase = re.escape(words.lower().removeprefix("the "))
        text = re.sub(rf"(?<!\w){phrase}(?!\w)", _REASON_OF[signal], text)
    return text


def _unknown(marked: str) -> list[str]:
    """Whatever is left once everything known is taken out."""
    forms = (
        rf"(?<=chance){_TO_WIN}|(?<=%) to win|\bagainst(?= [0-9])"
        rf"|{_NO_FAVOURITE}|\bfavourites?\b|{_CLUB}(?:'s?(?!\w))?|{_REASON}"
    )
    rest = _PERCENT.sub(" ", re.sub(forms, " ", marked))
    return [word for word in re.findall(r"[^\s.,;:]+", rest) if word not in ALLOWED]


def _uncheckable(sentence: str) -> list[str]:
    """Allowed words alone can still mislead: "the model sees only a draw"."""
    if not sentence.strip() or _PERCENT.search(sentence):
        return []
    if re.search(r"\b(?:draw|chances?)\b", sentence):
        return ["speaks of a chance without its number"]
    if "favourite" in sentence or re.search(_REASON, sentence):
        return []
    return ["a sentence without a chance, favourite or reason"]


def _wrong_chances(sentence: str, facts: MatchFacts) -> list[str]:
    """Percentages that aren't the chance of the clubs or draw they stand with."""
    chances = _chances(facts)
    found, start = [], 0
    for percent in _PERCENT.finditer(sentence):
        after = _BELONGS_TO_NEXT.match(sentence, percent.end())
        # Everyone named since the last percentage, for "both have a 38% chance".
        before = re.findall(rf"{_CLUB}|\bdraw\b", sentence[start:percent.start()])
        whose = [after[1]] if after else before
        if not whose or any(chances[w] != int(percent[1]) for w in whose):
            found.append(f"wrong chance: {percent[0]}")
        start = after.end() if after else percent.end()
    return found


def _wrong_favourite(sentence: str, facts: MatchFacts) -> list[str]:
    found = []
    real = None if facts.favourite == "neither" else _CLUB_OF[facts.favourite]
    if any((m[1] or m[2]) != real for m in _FAVOURITE.finditer(sentence)):
        found.append("wrong favourite")
    if _NO_FAVOURITE in sentence and real is not None:
        found.append("says there is no favourite")
    if "favourite" in _FAVOURITE.sub("", sentence).replace(_NO_FAVOURITE, ""):
        found.append("unclear who the favourite is")

    chances = _chances(facts)
    for claim in re.finditer(r"\b(?:highest|edge)\b", sentence):
        clubs = re.findall(_CLUB, sentence[:claim.start()])
        if not clubs or chances[clubs[-1]] < max(chances.values()):
            found.append("wrong club has the highest chance")
    return found


def _wrong_reasons(sentence: str, facts: MatchFacts) -> list[str]:
    """Reasons given to a club that the facts don't give to it.

    A sentence with a reason has to be about one club. With two, it would take grammar
    to know which reason goes with which.
    """
    given = {signal for signal, mark in _REASON_OF.items() if mark in sentence}
    if not given:
        return ["names no reason"] if _LEANS.search(sentence) else []
    clubs = set(re.findall(_CLUB, sentence))
    if len(clubs) != 1:
        return ["a reason without one clear club"]
    side: Side = "home" if clubs == {_HOME} else "away"
    real = {reason.signal for reason in facts.reasons if reason.favours == side}
    found = [f"wrong reason for {facts.club(side)}: {s}" for s in sorted(given - real)]
    if re.search(r"\bonly\b", sentence) and real - given:
        found.append(f"{facts.club(side)} has more reasons than the only one named")
    return found


def _chances(facts: MatchFacts) -> dict[str, int]:
    return {_HOME: facts.home_win, "draw": facts.draw, _AWAY: facts.away_win}


def template(facts: MatchFacts) -> str:
    """The same facts in fixed sentences, for when there is no AI text to show."""
    if facts.favourite == "neither":
        text = [
            f"The model sees no clear favourite: {facts.home_win}% for {facts.home}, "
            f"{facts.away_win}% for {facts.away} and {facts.draw}% for a draw."
        ]
    else:
        ahead, behind = (facts.home, facts.home_win), (facts.away, facts.away_win)
        if facts.favourite == "away":
            ahead, behind = behind, ahead
        text = [
            f"The model makes {ahead[0]} the favourite: {ahead[1]}% to win, against "
            f"{behind[1]}% for {behind[0]} and {facts.draw}% for a draw."
        ]
    # The club with the strongest reason comes first.
    for side in dict.fromkeys(reason.favours for reason in facts.reasons):
        signals = [r.signal for r in facts.reasons if r.favours == side]
        subject = _listed([WORDS[signal] for signal in signals])
        verb = "favour" if signals[0] in _PLURAL else "favours"
        if len(signals) > 1:
            verb = "both favour" if len(signals) == 2 else "all favour"
        text.append(f"{subject[0].upper()}{subject[1:]} {verb} {facts.club(side)}.")
    return " ".join(text)


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
