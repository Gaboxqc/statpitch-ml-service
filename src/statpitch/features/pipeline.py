"""One path from the stored tables to feature rows, for training and serving alike.

Training and live prediction used to assemble their inputs separately, in
`scripts/build_features.py` and `scripts/precompute_predictions.py`. Both looked
right. The live one passed fixtures under a different source's club names, so its
form and xG columns came out empty and nothing compared the two.

There is now one function. Training calls it without fixtures, live prediction
calls it with them, and `coverage_gap` measures whether the live rows are as well
populated as the rows the model learned from.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from statpitch import decision_config, paths, taxonomy
from statpitch.data import club_elo as ce
from statpitch.data import store
from statpitch.data.identity import ClubIndex, IdentityError, merge_conflicts
from statpitch.features import build as fb
from statpitch.models import training
from statpitch.models.european import TABLE_FORMATS
from statpitch.models.implied_goals import rates_by_match
from statpitch.models.ratings import RatingBook

log = logging.getLogger(__name__)

#: A live column may be this much emptier than in training before it is a fault.
MAX_COVERAGE_GAP = 0.25

#: How many of the latest seasons the model learned from stand for "training".
BASELINE_SEASONS = 2

#: In a cup, a result this close to a listed date is that fixture, not another meeting.
MAX_RESCHEDULE_DAYS = 5


@dataclass
class Assembled:
    """Feature rows, split into matches played and matches to come."""

    history: pd.DataFrame
    upcoming: pd.DataFrame
    index: ClubIndex
    #: Date of the newest result the features saw.
    results_through: pd.Timestamp
    #: The ratings as they stand after that result.
    ratings: RatingBook
    #: Every club spelling in the log -> its canonical name, latest season winning.
    spellings: dict[str, str]
    #: What `models.european` reads, for the UEFA matches of `history` and `upcoming`.
    #: Tables of their own, so that no extra column can reach the league model.
    european: pd.DataFrame
    european_upcoming: pd.DataFrame
    #: Club Elo at the start of the newest season, by canonical name.
    start_elo: dict[str, float]


def assemble(fixtures: pd.DataFrame | None = None) -> Assembled:
    """Build features for every played match and, if given, every fixture."""
    matches = store.load("matches")
    cups = store.load("cups")
    xg = store.load("match_xg")
    if matches.empty:
        raise FileNotFoundError("no match log; run `python -m statpitch.data.football_data`")

    index = ClubIndex.load()
    if fixtures is not None and not fixtures.empty:
        index = index.learn(matches, fixtures)
        fixtures = fixtures[~already_played(fixtures, [matches, cups], index)]

    raw = fb.merge_match_log(matches, cups, fixtures=fixtures)
    log_frame = index.apply(raw)
    _refuse_merged_league_clubs(raw, log_frame)

    ratings = RatingBook()
    elo = _elo_table()
    features = fb.build_features(
        log_frame,
        elo_lookup=_elo_lookup(log_frame, elo),
        xg_lookup=_pairs(xg, "home_xg", "away_xg"),
        ratings=ratings,
        shots_lookup=_pairs(matches, "home_shots_target", "away_shots_target"),
        price_lookup=rates_by_match(store.load("closing_odds")),
    )

    scheduled = set() if fixtures is None else set(fixtures["fixture_id"])
    is_live = features["match_id"].isin(scheduled)
    played = log_frame["home_goals"].notna()
    # Outcomes go on the played rows only. A fixture has none, and comparing two
    # missing scores would file it as an away win.
    history = fb.drop_burn_in(fb.attach_outcomes(features[~is_live], log_frame[played]))
    upcoming = features[is_live].reset_index(drop=True)
    details = [cups] if fixtures is None else [
        cups, fixtures.assign(match_id=fixtures["fixture_id"])
    ]
    return Assembled(
        history=history,
        upcoming=upcoming,
        european=european_rows(history, details, elo),
        european_upcoming=european_rows(upcoming, details, elo),
        start_elo=_start_elo(elo, str(log_frame["season"].max())),
        index=index,
        results_through=log_frame.loc[played, "date"].max(),
        ratings=ratings,
        spellings=_spellings(raw, log_frame, index),
    )


def already_played(
    fixtures: pd.DataFrame, results: list[pd.DataFrame], index: ClubIndex
) -> pd.Series:
    """Which listed fixtures already have a result.

    The fixture list is rebuilt weekly and results arrive daily, so by midweek it
    still lists last weekend. Predicting those again would describe a match with
    its own result in the ratings, and count it twice in both clubs' schedules.

    A league pairs two clubs once at each ground, so there the clubs are enough and
    a long postponement cannot hide the match. A cup can pair them twice, so there
    the dates must agree to within a few days.
    """
    def keys(frame: pd.DataFrame) -> pd.Series:
        named = index.apply(frame[["season", "home_team", "away_team"]])
        return pd.Series(
            list(zip(frame["competition_id"], named["season"], named["home_team"],
                     named["away_team"], strict=True)),
            index=frame.index, dtype=object,
        )

    leagues = _leagues()
    seasons = set(fixtures["season"])
    dates: dict[tuple, list[pd.Timestamp]] = {}
    for table in results:
        if table.empty:
            continue
        done = table[table["season"].isin(seasons) & table["home_goals"].notna()]
        for key, date in zip(keys(done), done["date"], strict=True):
            dates.setdefault(key, []).append(date)
    return pd.Series(
        [
            any(
                key[0] in leagues or abs((date - played).days) <= MAX_RESCHEDULE_DAYS
                for played in dates.get(key, [])
            )
            for key, date in zip(keys(fixtures), fixtures["date"], strict=True)
        ],
        index=fixtures.index, dtype=bool,
    )


def _spellings(
    raw: pd.DataFrame, canonical: pd.DataFrame, index: ClubIndex
) -> dict[str, str]:
    names = pd.concat(
        [
            pd.DataFrame(
                {"date": raw["date"], "raw": raw[side], "canonical": canonical[side]}
            )
            for side in ("home_team", "away_team")
        ]
    ).sort_values("date", kind="stable")
    seen = dict(zip(names["raw"].astype(str), names["canonical"].astype(str), strict=True))
    return {**index.formal, **seen}


def training_frame() -> pd.DataFrame:
    """Every played match with its features and outcome. About forty seconds."""
    return assemble().history


def coverage_gap(
    history: pd.DataFrame, upcoming: pd.DataFrame, columns: list[str]
) -> dict[str, float]:
    """Columns the live rows are missing far more often than recent training rows.

    Compared competition by competition over the latest two seasons the model learned
    from, because a league without Understat coverage has no xG in training either,
    and that is not a fault. The current season is not one of them: a fault that
    lasts would become its own yardstick.

    It can't see a source that stopped, because form and ratings keep their last
    values. `ops.model_health.check_sources` looks for that.
    """
    holdout = decision_config.config().benchmark.model_holdout_season
    gaps: dict[str, float] = {}
    for competition_id, live in upcoming.groupby("competition_id"):
        seen = history[history["competition_id"] == competition_id]
        seasons = training.eligible_seasons(seen, holdout)[-BASELINE_SEASONS:]
        if not seasons:
            continue
        recent = seen[seen["season"].isin(seasons)]
        gap = live[columns].isna().mean() - recent[columns].isna().mean()
        for column, value in gap[gap > MAX_COVERAGE_GAP].items():
            gaps[f"{competition_id}:{column}"] = round(float(value), 3)
    return gaps


def _pairs(frame: pd.DataFrame, home: str, away: str) -> dict[str, tuple[float, float]]:
    if frame.empty:
        return {}
    measured = frame[frame[home].notna() & frame[away].notna()]
    return dict(
        zip(
            measured["match_id"],
            zip(measured[home].astype(float), measured[away].astype(float), strict=True),
            strict=True,
        )
    )


def european_rows(
    features: pd.DataFrame, details: list[pd.DataFrame], elo: pd.DataFrame
) -> pd.DataFrame:
    """The inputs of `models.european`, for the UEFA matches among these rows.

    `details` are the tables that know each match's round and venue.
    """
    continental = {
        c.competition_id for c in taxonomy.registry()
        if c.competition_type == "continental_cup"
    }
    rows = features[features["competition_id"].isin(continental)].reset_index(drop=True)
    if rows.empty:
        return rows
    known = pd.concat(
        [d[["match_id", "stage", "format", "neutral_venue"]] for d in details if not d.empty]
    ).drop_duplicates("match_id", keep="last").set_index("match_id")
    found = known.reindex(rows["match_id"])
    rows["stage"] = found["stage"].to_numpy()
    rows["neutral_venue"] = found["neutral_venue"].to_numpy(dtype=bool)
    rows["table_phase"] = found["format"].isin(TABLE_FORMATS).to_numpy()

    # An early match must not see a rating from after it.
    starts = [
        min(ce.season_start(season), date)
        for season, date in zip(rows["season"], rows["date"], strict=True)
    ]
    keys = {
        side: list(zip(rows[f"{side}_team"], starts, strict=True)) for side in ("home", "away")
    }
    ratings = ce.season_start_ratings(elo, keys["home"] + keys["away"])
    for side, wanted in keys.items():
        rows[f"{side}_start_elo"] = [ratings.get(key, float("nan")) for key in wanted]
    return rows


def _start_elo(elo: pd.DataFrame, season: str) -> dict[str, float]:
    on = ce.season_start(season)
    ratings = ce.season_start_ratings(elo, [(c, on) for c in elo["clubelo_name"].unique()])
    return {club: rating for (club, _), rating in ratings.items()}


def _elo_table() -> pd.DataFrame:
    path = paths.processed_dir() / "elo_ratings_all.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["clubelo_name", "elo", "valid_from"])
    return pd.read_parquet(path, columns=["clubelo_name", "elo", "valid_from"])


def _elo_lookup(
    log_frame: pd.DataFrame, elo: pd.DataFrame
) -> dict[tuple[str, pd.Timestamp], float]:
    """Club Elo as of each match. Canonical names are already Club Elo's own."""
    pairs = [
        (club, date)
        for side in ("home_team", "away_team")
        for club, date in zip(log_frame[side], log_frame["date"], strict=True)
    ]
    return ce.build_lookup(elo, pairs)


def _leagues() -> set[str]:
    return {c.competition_id for c in taxonomy.registry() if c.competition_type == "league"}


def _refuse_merged_league_clubs(raw: pd.DataFrame, canonical: pd.DataFrame) -> None:
    """Two clubs in one league season must never share a name.

    Results and fixtures are checked separately. The current season is in both, so
    checked together every club would show up under two spellings.
    """
    in_league = raw["competition_id"].isin(_leagues())
    played = raw["home_goals"].notna()
    for rows in (in_league & played, in_league & ~played):
        conflicts = merge_conflicts(raw[rows], canonical[rows])
        if conflicts:
            raise IdentityError(f"distinct league clubs share a canonical name: {conflicts}")
