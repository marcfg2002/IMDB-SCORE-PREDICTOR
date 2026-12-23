"""Entrena con un ZIP sintético y comprueba el artefacto que usa la aplicación."""

import csv
import io
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import joblib

import train


class EndToEndTrainingTests(unittest.TestCase):
    def test_training_creates_a_usable_artifact(self) -> None:
        rng = random.Random(0)
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["type", *train.NUMERIC_COLUMNS.values(), train.GENRE_COLUMN, train.TARGET_COLUMN])
        for _ in range(200):
            wins = rng.randint(0, 20)
            writer.writerow(["movie", rng.randint(1950, 2015), rng.randint(60, 180), rng.randint(5, 50_000),
                             wins, rng.randint(0, 30), rng.choice(["Drama", "Comedy"]), round(5 + wins / 5, 1)])

        with tempfile.TemporaryDirectory() as directory:
            zip_path = Path(directory) / "mflix.zip"
            model_path = Path(directory) / "modelo.joblib"
            with ZipFile(zip_path, "w") as archive:
                archive.writestr(train.DEFAULT_CSV_NAME, buffer.getvalue())
            argv = ["train.py", "--dataset-zip", str(zip_path), "--model-path", str(model_path)]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                train.main()
            artifact = joblib.load(model_path)

        self.assertEqual(artifact["artifact_version"], 3)
        metrics = artifact["metadata"]["metrics"]
        self.assertLess(metrics["random_forest_mae"], metrics["baseline_mae"])
        movie = {"year": 2000, "runtime": 100, "imdb_votes": 900, "awards_wins": 5,
                 "awards_nominations": 5, "genre": "Drama"}
        for name in ("decision_tree", "random_forest", "neural_network"):
            self.assertEqual(len(artifact[name].predict([movie])), 1)


if __name__ == "__main__":
    unittest.main()
