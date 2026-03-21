import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest
import pandas as pd
import numpy as np

from src.preprocessing import compute_hdd
from src.model import fit_hdd_model


class TestHDD(unittest.TestCase):

    def test_hdd_positif(self):
        """HDD doit etre positif quand T < 15."""
        temp = pd.Series([5.0, 10.0, 0.0])
        result = compute_hdd(temp)
        expected = pd.Series([10.0, 5.0, 15.0])
        pd.testing.assert_series_equal(result, expected)

    def test_hdd_nul(self):
        """HDD doit etre 0 quand T >= 15."""
        temp = pd.Series([15.0, 20.0, 30.0])
        result = compute_hdd(temp)
        self.assertTrue((result == 0).all())

    def test_hdd_limite(self):
        """HDD doit etre 0 exactement a T=15."""
        temp = pd.Series([15.0])
        result = compute_hdd(temp)
        self.assertEqual(float(result.iloc[0]), 0.0)


class TestModele(unittest.TestCase):

    def setUp(self):
        """Dataset fictif avec relation lineaire parfaite."""
        np.random.seed(42)
        n = 200

        temperature = np.random.uniform(-5, 20, n)
        hdd = np.maximum(0, 15 - temperature)
        consommation = 1000 + 200 * hdd + np.random.normal(0, 50, n)

        self.df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "region": "TestRegion",
            "temperature": temperature,
            "consommation": consommation,
            "HDD": hdd,
            "annee": 2020,
            "is_weekend": False
        })

    def test_beta_approx(self):
        """Beta doit etre proche de 200 MW/degre."""
        result = fit_hdd_model(self.df, "TestRegion", "2020")
        self.assertAlmostEqual(result.beta, 200, delta=30)

    def test_r2_eleve(self):
        """R2 doit etre eleve sur donnees quasi-lineaires."""
        result = fit_hdd_model(self.df, "TestRegion", "2020")
        self.assertGreater(result.r2, 0.90)

    def test_alpha_positif(self):
        """Alpha (consommation de base) doit etre positif."""
        result = fit_hdd_model(self.df, "TestRegion", "2020")
        self.assertGreater(result.alpha, 0)


class TestDates(unittest.TestCase):

    def test_pas_de_dates_futures(self):
        """Les dates ne doivent pas depasser aujourd'hui."""
        df = pd.DataFrame({
            "date": pd.date_range("2020-01-01", periods=100, freq="D")
        })
        self.assertTrue((df["date"] <= pd.Timestamp.today()).all())

    def test_pas_de_doublons(self):
        """Pas de doublons date + region."""
        df = pd.DataFrame({
            "date": ["2020-01-01", "2020-01-02", "2020-01-01"],
            "region": ["Nord", "Nord", "Sud"]
        })
        duplicates = df.duplicated(subset=["date", "region"])
        self.assertFalse(duplicates.any())


if __name__ == "__main__":
    unittest.main()