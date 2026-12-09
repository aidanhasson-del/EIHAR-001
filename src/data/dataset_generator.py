"""Create reproducible independent synthetic raw observations, not movement sequences."""
from __future__ import annotations
import argparse
import csv
import random
from pathlib import Path
from .database import DEFAULT_DATABASE_PATH, OBSERVATION_COLUMNS, create_observation, get_observations, insert_observations, reset_synthetic_dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "synthetic" / "environmental_synthetic.csv"
ACTIVITY_NAMES = {0: "No person present", 1: "Standing", 2: "Sitting", 3: "Walking"}

def generate_observations(samples_per_class: int = 250, seed: int = 42) -> list[dict[str, object]]:
    if not isinstance(samples_per_class, int) or samples_per_class < 1: raise ValueError("samples_per_class must be a positive integer")
    rng, observations, timestamp = random.Random(seed), [], 0.0
    for label in range(4):
        for _ in range(samples_per_class):
            if label == 0: item = create_observation(timestamp, False, None, 0.0, None, None, False, label)
            else:
                item = create_observation(timestamp, True, rng.uniform(0.5, 6.0), rng.uniform(0.15, 1.0) if label == 3 else rng.uniform(0, .20), rng.uniform(0, 360), rng.uniform(.8, 1.5) if label == 2 else rng.uniform(1.3, 2.0), bool(rng.getrandbits(1)), label)
            observations.append(item); timestamp += 1.0
    rng.shuffle(observations); return observations

def export_raw_csv(rows: list[dict[str, object]], csv_path: str | Path = DEFAULT_CSV_PATH) -> Path:
    path = Path(csv_path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=OBSERVATION_COLUMNS); writer.writeheader(); writer.writerows(rows)
    return path

def regenerate_synthetic_dataset(samples_per_class: int = 250, seed: int = 42, database_path: str | Path = DEFAULT_DATABASE_PATH, csv_path: str | Path = DEFAULT_CSV_PATH) -> list[dict[str, object]]:
    """Replace rather than append synthetic data, then export its unmodified rows."""
    reset_synthetic_dataset(database_path); insert_observations(generate_observations(samples_per_class, seed), database_path)
    rows = get_observations(database_path); export_raw_csv(rows, csv_path); return rows

def _main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--samples-per-class", type=int, default=250); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH); parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH); args = parser.parse_args()
    rows = regenerate_synthetic_dataset(args.samples_per_class, args.seed, args.database, args.csv); print(f"Generated {len(rows)} raw observations at {args.database}\nExported CSV to {args.csv}")
if __name__ == "__main__": _main()
