"""SQLite storage for raw EIHAR observations; no preprocessing occurs here."""
from __future__ import annotations
import argparse
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "environmental.db"
OBSERVATION_COLUMNS = ("observation_id", "timestamp", "person_present", "distance", "movement_intensity", "body_orientation", "body_height", "speaking", "activity_label")

def create_observation(timestamp: float, person_present: bool, distance: float | None, movement_intensity: float, body_orientation: float | None, body_height: float | None, speaking: bool, activity_label: int) -> dict[str, object]:
    """Create a raw observation dictionary; insertion performs validation."""
    return {"timestamp": timestamp, "person_present": person_present, "distance": distance, "movement_intensity": movement_intensity, "body_orientation": body_orientation, "body_height": body_height, "speaking": speaking, "activity_label": activity_label}

@contextmanager
def database_connection(database_path: str | Path = DEFAULT_DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    """Commit on success, rollback on failure, and always close the connection."""
    path = Path(database_path); path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path); connection.row_factory = sqlite3.Row
    try:
        yield connection; connection.commit()
    except Exception:
        connection.rollback(); raise
    finally: connection.close()

def initialize_database(database_path: str | Path = DEFAULT_DATABASE_PATH) -> Path:
    with database_connection(database_path) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS observations (
            observation_id INTEGER PRIMARY KEY,
            timestamp REAL NOT NULL CHECK (timestamp >= 0),
            person_present INTEGER NOT NULL CHECK (person_present IN (0, 1)),
            distance REAL CHECK (distance IS NULL OR distance BETWEEN 0.5 AND 6.0),
            movement_intensity REAL NOT NULL CHECK (movement_intensity BETWEEN 0 AND 1.0),
            body_orientation REAL CHECK (body_orientation IS NULL OR body_orientation BETWEEN 0 AND 360),
            body_height REAL CHECK (body_height IS NULL OR body_height BETWEEN 0.8 AND 2.0),
            speaking INTEGER NOT NULL CHECK (speaking IN (0, 1)),
            activity_label INTEGER NOT NULL CHECK (activity_label IN (0, 1, 2, 3)),
            CHECK ((person_present = 1) OR (distance IS NULL AND body_orientation IS NULL AND body_height IS NULL AND movement_intensity = 0 AND speaking = 0))
        )""")
    return Path(database_path)

def _finite(value: object, name: str, allow_none: bool = False) -> float | None:
    if value is None and allow_none: return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number" + (" or None" if allow_none else ""))
    return float(value)

def validate_observation(observation: Mapping[str, object]) -> dict[str, object]:
    required = set(OBSERVATION_COLUMNS[1:]); missing = required - observation.keys()
    if missing: raise ValueError(f"Observation is missing fields: {sorted(missing)}")
    timestamp = _finite(observation["timestamp"], "timestamp")
    distance = _finite(observation["distance"], "distance", True)
    movement = _finite(observation["movement_intensity"], "movement_intensity")
    orientation = _finite(observation["body_orientation"], "body_orientation", True)
    height = _finite(observation["body_height"], "body_height", True)
    present, speaking, label = observation["person_present"], observation["speaking"], observation["activity_label"]
    if not isinstance(present, (bool, int)) or int(present) not in (0, 1): raise ValueError("person_present must be boolean")
    if not isinstance(speaking, (bool, int)) or int(speaking) not in (0, 1): raise ValueError("speaking must be boolean")
    if isinstance(label, bool) or not isinstance(label, int) or label not in range(4): raise ValueError("activity_label must be an integer from 0 to 3")
    if timestamp < 0 or not 0 <= movement <= 1: raise ValueError("timestamp or movement_intensity is out of range")
    if distance is not None and not 0.5 <= distance <= 6: raise ValueError("distance must be from 0.5 to 6.0")
    if orientation is not None and not 0 <= orientation <= 360: raise ValueError("body_orientation must be from 0 to 360")
    if height is not None and not 0.8 <= height <= 2: raise ValueError("body_height must be from 0.8 to 2.0")
    if not int(present):
        if (distance, orientation, height) != (None, None, None) or movement != 0 or int(speaking) != 0: raise ValueError("absence requires NULL physical measures, zero movement, and no speech")
    elif distance is None or orientation is None or height is None: raise ValueError("presence requires physical measurements")
    return {"timestamp": timestamp, "person_present": int(present), "distance": distance, "movement_intensity": movement, "body_orientation": orientation, "body_height": height, "speaking": int(speaking), "activity_label": label}

def insert_observations(observations: Sequence[Mapping[str, object]], database_path: str | Path = DEFAULT_DATABASE_PATH) -> list[int]:
    rows = [validate_observation(item) for item in observations]
    if not rows: return []
    initialize_database(database_path); fields = OBSERVATION_COLUMNS[1:]
    sql = f"INSERT INTO observations ({', '.join(fields)}) VALUES ({', '.join('?' for _ in fields)})"
    with database_connection(database_path) as connection:
        cursor = connection.cursor(); identifiers = []
        for row in rows:
            cursor.execute(sql, tuple(row[field] for field in fields)); identifiers.append(cursor.lastrowid)
    return identifiers

def insert_observation(observation: Mapping[str, object], database_path: str | Path = DEFAULT_DATABASE_PATH) -> int: return insert_observations([observation], database_path)[0]

def get_observations(database_path: str | Path = DEFAULT_DATABASE_PATH) -> list[dict[str, object]]:
    initialize_database(database_path)
    with database_connection(database_path) as connection: return [dict(row) for row in connection.execute("SELECT * FROM observations ORDER BY observation_id")]

def count_records(database_path: str | Path = DEFAULT_DATABASE_PATH) -> int:
    initialize_database(database_path)
    with database_connection(database_path) as connection: return connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]

def class_distribution(database_path: str | Path = DEFAULT_DATABASE_PATH) -> dict[int, int]:
    initialize_database(database_path); result = {label: 0 for label in range(4)}
    with database_connection(database_path) as connection:
        for row in connection.execute("SELECT activity_label, COUNT(*) total FROM observations GROUP BY activity_label"): result[row["activity_label"]] = row["total"]
    return result

def reset_synthetic_dataset(database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    initialize_database(database_path)
    with database_connection(database_path) as connection:
        connection.execute("DELETE FROM observations")

def _main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("command", choices=("init", "count", "distribution", "show")); parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH); args = parser.parse_args()
    if args.command == "init": print(initialize_database(args.database))
    elif args.command == "count": print(count_records(args.database))
    elif args.command == "distribution": print(class_distribution(args.database))
    else:
        for item in get_observations(args.database): print(item)
if __name__ == "__main__": _main()
