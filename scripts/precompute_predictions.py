"""Predict every upcoming fixture with the live goal model.

    python scripts/precompute_predictions.py [--artifact statpitch-...]

The deployed API cannot run the full model: it has neither xgboost nor the match
log that form is computed from. Both exist here, so the model runs offline and the
API reads a parquet of finished goal rates.

Feature rows come from `features.pipeline.assemble`, the same function training
uses. They used to be assembled separately here, under the fixture list's own club
names, which match nothing in the league history. Every live prediction was made
with form, xG and rest days missing, and nothing said so. `coverage_gap` now
compares the live rows with training rows and logs an error for each column that
is emptier than it should be.

UEFA matches come from the artifact's European model (`models.european`) when it has
one. It has its own inputs, and the league model's numbers and reasons for those
matches are replaced by its own.

Also written, from the same model and rows: `explanations.parquet` (FR-32), what moved
each club's goal rate; `reasons.parquet`, why one club is rated above the other, which
the website's bars and the written explanations read; and `rating_snapshot.json`, which
lets the API answer for pairings not listed here.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from statpitch import paths
from statpitch.features import pipeline
from statpitch.models import entrant_prior as ep
from statpitch.models import explain, live, reasons, release
from statpitch.models.goals import GoalModel
from statpitch.models.snapshot import FILENAME as SNAPSHOT_FILE
from statpitch.models.snapshot import MIN_MATCHES, RatingSnapshot

log = logging.getLogger("precompute")


def _select_artifact(name: str | None) -> tuple[Path, str]:
    """The model to predict with, downloaded if it is not here.

    `live.json` names it. MLflow is not asked, so its database can be down.
    Boosters are gitignored, so on GitHub `release.ensure_local` fetches the
    published file. Local copies win, so a developer who has just trained is not
    overwritten by whatever was last published.
    """
    try:
        version = name or live.read().version
        return release.ensure_local(version), version
    except (live.LiveError, release.ReleaseError) as error:
        raise SystemExit(f"no model to predict with: {error}") from error


def _known_clubs(model: GoalModel, rows: pd.DataFrame, side: str) -> pd.Series:
    """Whether the model has any evidence of how good this club is."""
    measured = rows[f"{side}_elo"].notna()
    if model.linear is None:
        return measured
    return measured | (rows[f"{side}_matches_played"] >= MIN_MATCHES)


def _fill_unrated(rows: pd.DataFrame) -> pd.DataFrame:
    """Give clubs without a Club Elo rating the pooled entrant level (FR-9).

    Only the older artifacts read the rating itself, and they answer nonsense
    without one: a fifth-tier side once came back at 52.9% to beat Dortmund.
    """
    pooled = ep.pooled_elo_from_file(paths.data_root() / "entrant_prior.json")
    if pooled is None:
        log.error("no entrant_prior.json; unrated clubs reach the model as nulls")
        return rows
    out = rows.copy()
    for side in ("home", "away"):
        out[f"{side}_elo"] = out[f"{side}_elo"].fillna(pooled)
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out


def _uefa_rows(assembled: pipeline.Assembled, model: GoalModel) -> pd.DataFrame:
    """The matches the European model predicts: none for an artifact without one."""
    rows = assembled.european_upcoming
    return rows if model.european is not None else rows.iloc[:0]


def _predict(
    model: GoalModel, rows: pd.DataFrame, uefa: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Goal rates, rho and 1X2 probabilities, with the European model's for `uefa`."""
    lambda_home, lambda_away = model.predict(rows)
    probabilities = model.predict_one_x_two(rows)
    # The fitted low-score correction travels with the rates it was fitted against;
    # serving has none of its own.
    rho = np.array([float(model.rho.get(str(c), 0.0)) for c in rows["competition_id"]])
    if model.european is not None and not uefa.empty:
        at = pd.Index(rows["match_id"]).get_indexer(uefa["match_id"])
        lambda_home[at], lambda_away[at] = model.european.predict(uefa)
        probabilities[at] = model.european.predict_one_x_two(uefa)
        rho[at] = 0.0
    return lambda_home, lambda_away, rho, probabilities


def _with_start_elo(rows: pd.DataFrame, uefa: pd.DataFrame) -> pd.DataFrame:
    """Show the ratings a UEFA prediction was made from, not the latest ones."""
    if uefa.empty:
        return rows
    out = rows.copy()
    mine = out["match_id"].isin(uefa["match_id"])
    for side in ("home", "away"):
        used = uefa.set_index("match_id")[f"{side}_start_elo"]
        out.loc[mine, f"{side}_elo"] = out.loc[mine, "match_id"].map(used)
    return out


def _explanations(
    model: GoalModel, rows: pd.DataFrame, uefa: pd.DataFrame
) -> pd.DataFrame:
    league = rows[~rows["match_id"].isin(uefa["match_id"])].reset_index(drop=True)
    parts = []
    if not league.empty:
        parts.append(explain.explanations_frame(model, league, league["match_id"]))
    if model.european is not None and not uefa.empty:
        parts.append(model.european.explanations_frame(uefa))
    return pd.concat(parts, ignore_index=True)


def _reasons(
    model: GoalModel, assembled: pipeline.Assembled, rows: pd.DataFrame, uefa: pd.DataFrame
) -> pd.DataFrame:
    """One row per match and signal: how much it favours the home club, in log rate.

    Every signal is kept, small and unnamed ones too, so that a match's values add up
    to log(home goals / away goals). `match_facts` decides what a reader sees.
    """
    league = rows[~rows["match_id"].isin(uefa["match_id"])].reset_index(drop=True)
    parts = []
    if not league.empty:
        parts.append(reasons.centre(
            reasons.differences(model, league), league["competition_id"],
            reasons.typical_differences(model, assembled.history),
        ).assign(fixture_id=league["match_id"]))
    if model.european is not None and not uefa.empty:
        parts.append(reasons.centre(
            reasons.european_differences(model.european, uefa), uefa["competition_id"],
            reasons.typical_european_differences(model.european, assembled.european),
        ).assign(fixture_id=uefa["match_id"]))
    return pd.concat(parts, ignore_index=True).melt(
        id_vars="fixture_id", var_name="signal", value_name="value"
    )


def _report_gaps(assembled: pipeline.Assembled, columns: list[str]) -> None:
    gaps = pipeline.coverage_gap(assembled.history, assembled.upcoming, columns)
    for column, gap in sorted(gaps.items()):
        log.error(
            "%s is missing on %.0f%% more live fixtures than training matches",
            column, 100 * gap,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    fixtures_path = paths.fixtures_file()
    if not fixtures_path.exists():
        log.error("no fixtures; run scripts/build_fixtures.py first")
        return 1

    artifact_dir, version = _select_artifact(args.artifact)
    model = GoalModel.load(artifact_dir)

    fixtures = pd.read_parquet(fixtures_path)
    assembled = pipeline.assemble(fixtures)
    rows = assembled.upcoming
    if rows.empty:
        log.error("no feature rows produced for scheduled fixtures")
        return 1

    # The artifact says what it reads. Which columns the current code would train
    # on is a different question, and differs whenever the promoted model is older.
    missing = [c for c in model.feature_columns if c not in rows.columns]
    if missing:
        log.error("%s needs columns the pipeline no longer builds: %s", version, missing)
        return 1
    _report_gaps(assembled, model.feature_columns)
    uefa = _uefa_rows(assembled, model)
    rows = _with_start_elo(rows, uefa)

    known = {side: _known_clubs(model, rows, side) for side in ("home", "away")}
    source = {
        side: np.select(
            [rows[f"{side}_elo"].notna(), known[side]],
            ["club_elo", "learned"],
            default="pooled_prior",
        )
        for side in ("home", "away")
    }
    # With no evidence on either club the model discriminates on noise, so those
    # fixtures are left out and the API's own fallback answers for them. One known
    # club is enough to say something.
    keep = (known["home"] | known["away"]).to_numpy()
    if not keep.all():
        log.warning(
            "%d fixture(s) between two unknown clubs left to the fallback",
            int((~keep).sum()),
        )
    rows = _fill_unrated(rows)[keep].reset_index(drop=True)
    uefa = uefa[uefa["match_id"].isin(rows["match_id"])].reset_index(drop=True)

    lambda_home, lambda_away, rho, probabilities = _predict(model, rows, uefa)

    # Rows carry canonical club names; the API and the card join on the fixture
    # list's own.
    listed = fixtures.set_index("fixture_id").loc[rows["match_id"]]
    out = pd.DataFrame(
        {
            "fixture_id": rows["match_id"],
            "competition_id": rows["competition_id"],
            "date": rows["date"],
            "home_team": listed["home_team"].to_numpy(),
            "away_team": listed["away_team"].to_numpy(),
            "lambda_home": lambda_home,
            "lambda_away": lambda_away,
            "rho": rho,
            "prob_home": probabilities[:, 0],
            "prob_draw": probabilities[:, 1],
            "prob_away": probabilities[:, 2],
            "home_elo": rows["home_elo"],
            "away_elo": rows["away_elo"],
            "home_rating_source": source["home"][keep],
            "away_rating_source": source["away"][keep],
            "results_through": str(assembled.results_through.date()),
            "model_version": version,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    explanations = _explanations(model, rows, uefa)
    explanations["model_version"] = version
    why = _reasons(model, assembled, rows, uefa)
    why["model_version"] = version

    processed = paths.processed_dir()
    # Fixtures played since the list was built keep the prediction they had. A new
    # one would know the score.
    done = set(fixtures["fixture_id"]) - set(assembled.upcoming["match_id"])
    out = _keep_published(out, processed / "predictions.parquet", done)
    explanations = _keep_published(explanations, processed / "explanations.parquet", done)
    why = _keep_published(why, processed / "reasons.parquet", done)
    out.to_parquet(processed / "predictions.parquet", index=False)
    explanations.to_parquet(processed / "explanations.parquet", index=False)
    why.to_parquet(processed / "reasons.parquet", index=False)
    _write_snapshot(assembled, model, version, processed / SNAPSHOT_FILE)
    log.info(
        "wrote %d predictions using %s, results through %s (mean lambda %.2f v %.2f)",
        len(rows), version, assembled.results_through.date(),
        float(np.mean(lambda_home)), float(np.mean(lambda_away)),
    )
    return 0


def _keep_published(new: pd.DataFrame, path: Path, fixture_ids: set[str]) -> pd.DataFrame:
    if not fixture_ids or not path.exists():
        return new
    published = pd.read_parquet(path)
    kept = published[published["fixture_id"].isin(fixture_ids)]
    log.info("%s: kept %d rows for fixtures already played", path.name, len(kept))
    # New rows first: the API reads the file's `results_through` from the first.
    return pd.concat([new, kept], ignore_index=True) if len(kept) else new


def _write_snapshot(
    assembled: pipeline.Assembled, model: GoalModel, version: str, path: Path
) -> None:
    """Ratings for the API's own use; removed when the model has no use for them."""
    if model.linear is None:
        path.unlink(missing_ok=True)
        return
    RatingSnapshot(
        book=assembled.ratings,
        glm=model.linear,
        season=str(assembled.upcoming["season"].max()),
        model_version=version,
        results_through=str(assembled.results_through.date()),
        rho={str(k): float(v) for k, v in model.rho.items()},
        aliases=assembled.spellings,
        european=model.european,
        start_elo=assembled.start_elo,
    ).save(path)


if __name__ == "__main__":
    raise SystemExit(main())
