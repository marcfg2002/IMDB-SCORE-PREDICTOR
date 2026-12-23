"""Comprueba que la aplicación arranca con el modelo incluido y reacciona a los controles."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(APP, default_timeout=60).run()

    def _panel(self) -> str:
        return next(m.value for m in self.app.markdown if "Nota estimada" in m.value)

    def test_app_starts_without_errors(self) -> None:
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertTrue(any("20.563 películas" in m.value for m in self.app.markdown))

    def test_changing_votes_updates_the_estimate(self) -> None:
        before = self._panel()
        votes = next(n for n in self.app.number_input if n.label == "Votos IMDb")
        votes.set_value(1_000_000).run()
        self.assertFalse(self.app.exception)
        self.assertIn("1.000.000 votos", self._panel())
        self.assertNotEqual(before, self._panel())


if __name__ == "__main__":
    unittest.main()
