"""One name per club, whichever source spelled it.

Three sources write the same club three ways: football-data.co.uk says "Bayern
Munich", openfootball says "FC Bayern München", Club Elo says "Bayern". Ratings
were always looked up through alias maps, so ratings were right. Everything keyed
on the raw string was not, and the feature builder keys rolling form on the raw
string.

Two things followed, and neither raised:

* **Live fixtures had no league form.** A scheduled Bundesliga match is listed
  under openfootball's names, the league history under football-data's. The two
  never met, so an upcoming fixture was described by whatever that club had done
  in a *cup*, or by nothing. Rolling xG was null on every live fixture. The model
  was evaluated with those columns full and served with them empty.
* **Form did not cross competitions.** Design §4 and FR-17 require a midweek
  European tie to count towards Saturday's congestion. Only 21 of 1,109 cup club
  names were spelled like their league counterpart, so for almost every club it
  did not.

`ClubIndex` maps every spelling to one canonical name, Club Elo's where it has
one because that is the target the existing, hand-verified alias tables already
point at. A name nothing resolves is returned unchanged: an unmerged club loses
some history, a wrongly merged one silently acquires somebody else's.

`merge_conflicts` is the guard on the second failure. Two clubs that appear in the
same league season are different clubs, so if they canonicalise to one name the
map is wrong.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from statpitch import paths
from statpitch.data import club_elo as ce
from statpitch.data import football_data_live as live

log = logging.getLogger(__name__)

_AWARDED = re.compile(r"\s*\[awarded\]\s*$")

#: Alias files written by the two mapping scripts, in increasing precedence.
MAP_FILES = ("cup_club_elo_map.json", "fixture_club_elo_map.json")

#: openfootball and football-data names -> canonical, for clubs the generated maps
#: miss. Hand-checked. Each is a club that also plays in one of the covered
#: leagues, which is what makes the join worth having: without "Manchester City"
#: here, every one of its Champions League matches belonged to nobody.
EXTRA_ALIASES: dict[str, str] = {
    # England
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Brighton & Hove Albion": "Brighton",
    "Wolverhampton Wanderers": "Wolves",
    "West Bromwich Albion": "West Brom",
    "Queens Park Rangers": "QPR",
    "Sheffield Wednesday": "Sheffield Weds",
    # Germany
    "Bayern München": "Bayern",
    "Bor. Mönchengladbach": "Gladbach",
    "1. FC Kaiserslautern": "Lautern",
    # Spain
    "Espanyol Barcelona": "Espanyol",
    "Granada CF": "Granada",
    # Italy
    "Lazio Roma": "Lazio",
    # France
    "Paris Saint-Germain": "Paris SG",
    "Stade Rennais": "Rennes",
    # Portugal
    "Sporting Clube de Portugal": "Sporting",
    "Sporting CP": "Sporting",
    "Sport Lisboa e Benfica": "Benfica",
    "Sporting Braga": "Sp Braga",
    "Sporting Clube de Braga": "Sp Braga",
    "Vitória Guimarães": "Guimaraes",
    "CF Estrela da Amadora": "Estrela Amadora",
    "CD Nacional": "Nacional",
    "CD Santa Clara": "Santa Clara",
    "GD Estoril Praia": "Estoril",
    "Académico de Viseu FC": "Academico Viseu",
    # Netherlands
    "PSV": "PSV",
    "PSV Eindhoven": "PSV",
    "AZ": "Alkmaar",
    "NEC": "Nijmegen",
    "FC Twente '65": "Twente",
    "FC Twente": "Twente",
    "ADO Den Haag": "Den Haag",
    "SC Cambuur-Leeuwarden": "Cambuur",
    "Fortuna Sittard": "For Sittard",
    "Telstar 1963": "Telstar",
    "Willem II Tilburg": "Willem II",
    "FC Groningen": "Groningen",
    "PEC Zwolle": "Zwolle",
    "SBV Excelsior": "Excelsior",
    "SC Heerenveen": "Heerenveen",
    # Portugal
    "CS Marítimo": "Maritimo",
    "Casa Pia AC": "Casa Pia",
    "FC Alverca": "Alverca",
    "FC Arouca": "Arouca",
    "FC Famalicão": "Famalicao",
    "Gil Vicente FC": "Gil Vicente",
    "Moreirense FC": "Moreirense",
    "Rio Ave FC": "Rio Ave",
    # Turkey
    "Amed": "Amedspor",
    "Eyüpspor": "Eyupspor",
    "Gaziantep FK": "Gaziantep",
    "Gençlerbirligi": "Genclerbirligi",
    "Atiker Konyaspor": "Konyaspor",
    "Aytemiz Alanyaspor": "Alanyaspor",
    "BB Erzurumspor": "Erzurum BB",
    "Göztepe": "Goeztepe",
    "Çorum": "Corum",
    "İstanbul Başakşehir": "Bueyueksehir",
    "Çaykur Rizespor": "Rizespor",
    # ESPN's spellings, for the cups it supplies (`data.espn`). Hand-checked
    # against Club Elo's list and past cup results. A name mapped to itself is a
    # club we know but have no rating for; a name missing here is left out.
    # Germany
    "Bahlinger SC 1929": "Bahlinger SC",
    "Eintracht Trier": "Trier",
    "FC Cologne": "Koeln",
    "FC Erzgebirge Aue": "Aue",
    "HEBC Hamburg": "HEBC Hamburg",
    "Hamburg SV": "Hamburg",
    "Hemelingen": "SV Hemelingen",
    "Hertha Berlin": "Hertha",
    "Karlsruher SC": "Karlsruhe",
    "Lüneburger SK Hansa": "Lüneburger SK Hansa",
    "SC St. Tönis": "SC St. Tönis",
    "SC Verl 1924": "SC Verl",
    "SG Sonnenhof Großaspch": "SG Sonnenhof Großaspach",
    "SV Elversberg": "Elversberg",
    "SV Waldhof Mannheim": "Waldhof",
    "Saarbrücken": "Saarbruecken",
    "Schott": "TSV Schott Mainz",
    "St. Pauli": "St Pauli",
    "TSG Hoffenheim": "Hoffenheim",
    "TSV 1860 Munich": "Muenchen 60",
    "TSV Eintracht Braunschweig": "Braunschweig",
    "VFB Krieschow": "VFB Krieschow",
    "VfL Osnabruck": "Osnabrueck",
    "Westfalia Rhynern": "Westfalia Rhynern",
    # Europe
    "AEK Athens": "AEK",
    # Not Club Elo's "Ararat", which is another club from Yerevan.
    "Ararat-Armenia": "Ararat-Armenia",
    "Bodo/Glimt": "Bodoe Glimt",
    "Celta Vigo": "Celta",
    "Club Brugge": "Brugge",
    "Hapoel Be'er": "Beer-Sheva",
    "Internazionale": "Inter",
    "Jagiellonia Bialystok": "Jagiellonia",
    "LASK Linz": "LASK",
    "Lech Poznan": "Lech",
    "NEC Nijmegen": "Nijmegen",
    "OFI Crete": "OFI",
    "Olympiacos": "Olympiakos",
    "Omonia Nicosia": "Omonia Nikosia",
    "Slavia Prague": "Slavia Praha",
    "Sparta Prague": "Sparta Praha",
    "Torreense": "Torreense",
    "Union St.-Gilloise": "Union Saint-Gilloise",
    "Viking FK": "Viking",
    # The Conference League's. Club Elo's list has "Braga", but the leagues' results
    # call that club "Sp Braga", so unmapped it would pass for a second club.
    "AGF": "Aarhus",
    "Ajax Amsterdam": "Ajax",
    "Braga": "Sp Braga",
    "Egnatia": "Egnatia",
    "F.C. København": "FC Kobenhavn",
    "FC Thun": "Thun",
    "Hajduk Split": "Hajduk",
    "Iberia 1999": "Iberia 1999",
    "Inter D'Escaldes": "Inter d'Escaldes",
    "Kairat Almaty": "Kairat",
    # Not "FK Žalgiris", which is the club from Vilnius.
    "Kauno Zalgiris": "Kauno Zalgiris",
    "KuPS Kuopio": "KuPS",
    "Mjällby AIF": "Mjaellby",
    "Pafos": "Pafos",
    "Red Star Belgrade": "Crvena Zvezda",
    # Not "FK RFS", which is also from Riga.
    "Riga FC": "Riga FC",
    "Sint-Truidense": "St Truiden",
    # Not Club Elo's "Craiova 1948", which is another club from the same city.
    "Universitatea Craiova": "Craiova",
    # The same clubs in past cup results, so their history follows them.
    "CS Universitatea Craiova": "Craiova",
    "Egnatia Rrogozhine": "Egnatia",
    "FC Ararat-Armenia": "Ararat-Armenia",
    "FC Iberia 1999": "Iberia 1999",
    "FK Bodø/Glimt": "Bodoe Glimt",
    "FK Crvena Zvezda": "Crvena Zvezda",
    "FK Jablonec": "Jablonec",
    "Ferencvárosi TC": "Ferencvaros",
    "Hapoel Be'er Sheva": "Beer-Sheva",
    "Inter Club d'Escaldes": "Inter d'Escaldes",
    "PAE Olympiakos SFP": "Olympiakos",
    "Pafos FC": "Pafos",
    "Paphos FC": "Pafos",
    "Royale Union Saint-Gilloise": "Union Saint-Gilloise",
    "ŠK Slovan Bratislava": "Slovan Bratislava",
}

#: Clubs the generated maps attach to a bigger namesake. They are different clubs,
#: and the damage was real: Viktoria Köln carried 1. FC Köln's rating, and seven
#: Spanish regional sides carried Atlético Madrid's. Found by `merge_conflicts`,
#: then checked by hand. They keep their own names.
NOT_THE_SAME_CLUB: frozenset[str] = frozenset(
    {
        "Viktoria Köln", "TSV Schott Mainz", "Türkgücü München",
        "Atlético Astorga", "Atlético Baleares", "Atlético Espeleño",
        "Atlético Saguntino", "Atlético Sanluqueño CF", "Atlético de Lugones",
        "CD Atlético Paso", "CD Cristo Atlético", "SD Logroñés",
        "Ceuta 6 de Junio", "Deportivo Murcia", "Racing Murcia FC", "Xerez DFC",
        "Oxford City", "1. FC Phönix Lübeck", "MOS Caen", "Liancourt Clermont",
        "AC Paris 15", "TA Rennes", "Olympique de Valence", "Valence FC",
    }
)


class IdentityError(RuntimeError):
    """Two different clubs resolved to one canonical name."""


@dataclass
class ClubIndex:
    """Resolves any source's club name to one canonical name."""

    #: openfootball name -> canonical.
    formal: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, processed: Path | None = None) -> ClubIndex:
        """Read the committed alias maps; curated entries win over derived ones."""
        processed = processed or paths.processed_dir()
        formal: dict[str, str] = {}
        for name in MAP_FILES:
            path = processed / name
            if path.exists():
                formal.update(
                    json.loads(path.read_text(encoding="utf-8")).get("matched", {})
                )
        formal.update(ce.OPENFOOTBALL_ALIASES)
        formal.update(EXTRA_ALIASES)
        return cls(
            formal={k: v for k, v in formal.items() if k not in NOT_THE_SAME_CLUB}
        )

    def canonical(self, name: object, season: str | int | None = None) -> str:
        """The canonical name for a club, or the name unchanged if unknown."""
        # openfootball appends "[awarded]" to a club's name when a result was
        # decided off the pitch, which otherwise reads as a second club.
        key = _AWARDED.sub("", str(name)).strip()
        if key in self.formal:
            return self.formal[key]
        return ce.resolve_alias(key, season)

    def learn(self, matches: pd.DataFrame, fixtures: pd.DataFrame) -> ClubIndex:
        """Extend the index with fixture names the alias maps cannot place.

        A club promoted this summer may have no Club Elo entry, so no alias. It
        does appear in the league's own result file once the season starts, under
        football-data's spelling, and `resolve_clubs` already pairs the two with a
        rule strict enough to reject "Paris SG" for "Paris FC".

        The pairing is restricted to clubs in that competition's latest season,
        which is what keeps the candidate pool small enough for the rule to hold.
        """
        formal = dict(self.formal)
        for competition_id, listed in fixtures.groupby("competition_id"):
            history = matches[matches["competition_id"] == competition_id]
            if history.empty:
                continue
            season = listed["season"].iloc[0]
            current = history[history["season"] == season]
            if current.empty:
                continue
            listed_names = sorted(set(listed["home_team"]) | set(listed["away_team"]))
            played_names = sorted(set(current["home_team"]) | set(current["away_team"]))
            resolution = live.resolve_clubs(played_names, listed_names, str(competition_id))
            for source_name, formal_name in resolution.mapping.items():
                target = self.canonical(source_name, season)
                known = formal.get(formal_name)
                if known is not None and known != target:
                    # The result file is the stronger witness: it names the club
                    # actually playing in this league this season.
                    log.warning(
                        "identity: %s was %r and is %r in this season's results",
                        formal_name, known, target,
                    )
                formal[formal_name] = target
            if resolution.unmatched:
                log.warning(
                    "identity: %s has %d club(s) in its results that match no "
                    "listed fixture name: %s",
                    competition_id, len(resolution.unmatched),
                    ", ".join(resolution.unmatched),
                )
        return ClubIndex(formal=formal)

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rewrite `home_team` / `away_team` to canonical names."""
        out = frame.copy()
        for side in ("home_team", "away_team"):
            out[side] = [
                self.canonical(club, season)
                for club, season in zip(out[side], out["season"], strict=True)
            ]
        return out


def merge_conflicts(
    raw: pd.DataFrame, canonical: pd.DataFrame
) -> dict[tuple[str, str, str], list[str]]:
    """Canonical names that swallowed two clubs from one competition season.

    Both frames must be row-aligned. Keyed on (competition, season, canonical).
    """
    parts = [
        pd.DataFrame(
            {
                "competition_id": raw["competition_id"].to_numpy(),
                "season": raw["season"].to_numpy(),
                "raw": raw[side].astype(str).to_numpy(),
                "canonical": canonical[side].astype(str).to_numpy(),
            }
        )
        for side in ("home_team", "away_team")
    ]
    names = pd.concat(parts, ignore_index=True).drop_duplicates()
    grouped = names.groupby(["competition_id", "season", "canonical"])["raw"]
    return {
        key: sorted(values) for key, values in grouped.unique().items() if len(values) > 1
    }
