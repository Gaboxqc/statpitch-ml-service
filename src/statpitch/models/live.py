"""Which model is live, for everything that runs without MLflow (design D2).

Promotion writes `models/live.json` and then moves the `live` label in MLflow.
The daily predictions read only this file, so they run when MLflow's database is
down. A missing or broken file is an error: guessing a version could serve one
that the gate refused.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from statpitch import paths

FILENAME = "live.json"


class LiveError(RuntimeError):
    pass


@dataclass(frozen=True)
class Live:
    version: str
    promoted_at: str


def path() -> Path:
    return paths.models_dir() / FILENAME


def read() -> Live:
    try:
        raw = json.loads(path().read_text(encoding="utf-8"))
        found = Live(version=raw["version"], promoted_at=raw["promoted_at"])
    except FileNotFoundError as error:
        raise LiveError(f"{path()} is missing, so no model is live") from error
    except (ValueError, KeyError, TypeError) as error:
        raise LiveError(f"{path()} cannot be read: {error!r}") from error
    if not isinstance(found.version, str) or not found.version:
        raise LiveError(f"{path()} names no version")
    return found


def write(version: str) -> Live:
    """Make `version` the live one, unless it already is."""
    if path().exists():
        try:
            current = read()
        except LiveError:
            pass  # promoting is how a broken file gets repaired
        else:
            if current.version == version:
                return current
    new = Live(version=version, promoted_at=datetime.now(UTC).isoformat(timespec="seconds"))
    path().parent.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(asdict(new), indent=2) + "\n", encoding="utf-8")
    return new
