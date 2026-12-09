import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.data.database import OBSERVATION_COLUMNS, class_distribution, count_records, get_observations, initialize_database
from src.data.dataset_generator import generate_observations, regenerate_synthetic_dataset

class DataInfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); base = Path(self.temp.name)
        self.database, self.csv = base / "environmental.db", base / "raw.csv"
    def tearDown(self): self.temp.cleanup()
    def test_schema_generation_ranges_and_missing_values(self):
        initialize_database(self.database)
        connection = sqlite3.connect(self.database)
        try:
            columns = [row[1] for row in connection.execute("PRAGMA table_info(observations)")]
        finally:
            connection.close()
        self.assertEqual(columns, list(OBSERVATION_COLUMNS))
        rows = regenerate_synthetic_dataset(database_path=self.database, csv_path=self.csv)
        self.assertEqual(len(rows), 1000); self.assertEqual(count_records(self.database), 1000)
        self.assertEqual(class_distribution(self.database), {0: 250, 1: 250, 2: 250, 3: 250})
        for row in rows:
            self.assertIn(row["activity_label"], range(4)); self.assertTrue(0 <= row["movement_intensity"] <= 1)
            if row["activity_label"] == 0:
                self.assertEqual((row["distance"], row["body_orientation"], row["body_height"], row["movement_intensity"], row["speaking"]), (None, None, None, 0.0, 0))
            else:
                self.assertTrue(.5 <= row["distance"] <= 6); self.assertTrue(0 <= row["body_orientation"] <= 360)
                self.assertTrue(.8 <= row["body_height"] <= 2)
    def test_seed_is_reproducible_and_regeneration_does_not_duplicate(self):
        self.assertEqual(generate_observations(seed=7), generate_observations(seed=7))
        regenerate_synthetic_dataset(seed=7, database_path=self.database, csv_path=self.csv)
        first = get_observations(self.database)
        regenerate_synthetic_dataset(seed=7, database_path=self.database, csv_path=self.csv)
        self.assertEqual(first, get_observations(self.database)); self.assertEqual(count_records(self.database), 1000)
    def test_csv_matches_stored_raw_rows(self):
        rows = regenerate_synthetic_dataset(database_path=self.database, csv_path=self.csv)
        with self.csv.open(newline="", encoding="utf-8") as handle: exported = list(csv.DictReader(handle))
        self.assertEqual(len(exported), len(rows))
        self.assertEqual([int(row["observation_id"]) for row in exported], [row["observation_id"] for row in rows])
        self.assertEqual(exported[0]["distance"], "" if rows[0]["distance"] is None else str(rows[0]["distance"]))

if __name__ == "__main__": unittest.main()
