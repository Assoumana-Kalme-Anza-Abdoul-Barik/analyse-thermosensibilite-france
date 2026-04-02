import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest
import pandas as pd
import numpy as np
import warnings

from src.preprocessing import compute_hdd
from src.model import (
    preparer_panel,
    get_colonnes_saison,
    filtrer_periode,
    estimer_beta_par_region,
    estimer_beta_par_periode,
    estimer_beta_croise,
    PERIODES,
)


# =========================================================================================
# HELPERS
# =========================================================================================

def make_fake_df(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """
    Génère un DataFrame fictif multi-régions avec relation HDD → Conso linéaire.
    Couvre 2016-2024 pour être compatible avec les 3 périodes de PERIODES.
    """
    np.random.seed(seed)

    regions = [
        "Auvergne-Rhône-Alpes", "Île-de-France", "Occitanie",
        "Bretagne", "Grand Est", "Normandie",
    ]

    blocs = []
    dates = pd.date_range("2016-01-01", "2024-12-31", freq="D")
    dates_sample = pd.DatetimeIndex(
        np.random.choice(dates, size=n // len(regions), replace=False)
    ).sort_values()

    for region in regions:
        temperature  = np.random.uniform(-5, 25, len(dates_sample))
        hdd          = np.maximum(0, 15 - temperature)
        consommation = 1000 + 200 * hdd + np.random.normal(0, 50, len(dates_sample))
        mois         = dates_sample.month

        blocs.append(pd.DataFrame({
            "date":         dates_sample,
            "region":       region,
            "temperature":  temperature,
            "consommation": consommation,
            "HDD":          hdd,
            "annee":        dates_sample.year,
            "mois":         mois,
            "jour_semaine": dates_sample.dayofweek,
            "is_weekend":   dates_sample.dayofweek >= 5,
            "vague_froid":  temperature < 5,
            "saison":       pd.cut(
                mois,
                bins=[0, 2, 5, 8, 11, 12],
                labels=["Hiver", "Printemps", "Été", "Automne", "Hiver"],
                ordered=False
            ).astype(str),
        }))

    return pd.concat(blocs, ignore_index=True)


# =========================================================================================
# TESTS HDD
# =========================================================================================

class TestHDD(unittest.TestCase):

    def test_hdd_positif(self):
        """HDD doit être positif quand T < 15."""
        temp     = pd.Series([5.0, 10.0, 0.0])
        result   = compute_hdd(temp)
        expected = pd.Series([10.0, 5.0, 15.0])
        pd.testing.assert_series_equal(result, expected)

    def test_hdd_nul(self):
        """HDD doit être 0 quand T >= 15."""
        temp   = pd.Series([15.0, 20.0, 30.0])
        result = compute_hdd(temp)
        self.assertTrue((result == 0).all())

    def test_hdd_limite(self):
        """HDD doit être 0 exactement à T=15."""
        temp   = pd.Series([15.0])
        result = compute_hdd(temp)
        self.assertEqual(float(result.iloc[0]), 0.0)


# =========================================================================================
# TESTS PANEL
# =========================================================================================

class TestPanel(unittest.TestCase):

    def setUp(self):
        self.df       = make_fake_df()
        self.df_panel = preparer_panel(self.df)

    def test_multiindex(self):
        """Le panel doit avoir un MultiIndex (region, date)."""
        self.assertEqual(self.df_panel.index.names, ["region", "date"])

    def test_is_hiver_binaire(self):
        """is_hiver doit être 0 ou 1 uniquement."""
        vals = self.df_panel["is_hiver"].unique()
        self.assertTrue(set(vals).issubset({0, 1}))

    def test_is_weekend_int(self):
        """is_weekend doit être encodé en int."""
        self.assertEqual(self.df_panel["is_weekend"].dtype, int)

    def test_vague_froid_int(self):
        """vague_froid doit être encodé en int."""
        self.assertEqual(self.df_panel["vague_froid"].dtype, int)

    def test_get_colonnes_saison(self):
        """get_colonnes_saison doit retourner ['is_hiver']."""
        cols = get_colonnes_saison(self.df_panel)
        self.assertEqual(cols, ["is_hiver"])

    def test_filtrer_periode(self):
        """filtrer_periode doit retourner uniquement les dates dans l'intervalle."""
        sub   = filtrer_periode(self.df_panel, "2020-01-01", "2021-12-31")
        dates = sub.index.get_level_values("date")
        self.assertTrue((dates >= "2020-01-01").all())
        self.assertTrue((dates <= "2021-12-31").all())

    def test_filtrer_periode_vide(self):
        """filtrer_periode hors plage doit retourner un DataFrame vide."""
        sub = filtrer_periode(self.df_panel, "2050-01-01", "2050-12-31")
        self.assertEqual(len(sub), 0)


# =========================================================================================
# TESTS MODÈLE — β PAR RÉGION
# =========================================================================================

class TestBetaParRegion(unittest.TestCase):

    def setUp(self):
        df            = make_fake_df(n=600)
        df_panel      = preparer_panel(df)
        saison_cols   = get_colonnes_saison(df_panel)
        self.results  = estimer_beta_par_region(df_panel, saison_cols)

    def test_colonnes_presentes(self):
        """Le DataFrame résultat doit contenir les colonnes attendues."""
        for col in ["region", "beta_HDD", "beta_se", "ci_low", "ci_high", "r2", "p_value", "n"]:
            self.assertIn(col, self.results.columns)

    def test_beta_approx(self):
        """beta_HDD doit être proche de 200 MW/°C pour toutes les régions."""
        betas = self.results["beta_HDD"].dropna()
        for beta in betas:
            self.assertAlmostEqual(beta, 200, delta=50,
                msg=f"beta_HDD={beta:.1f} trop éloigné de 200")

    def test_r2_eleve(self):
        """R² doit être élevé sur données quasi-linéaires."""
        r2s = self.results["r2"].dropna()
        self.assertTrue((r2s > 0.85).all(),
            msg=f"R² trop faibles : {r2s.values}")

    def test_tri_decroissant(self):
        """Les résultats doivent être triés par beta_HDD décroissant."""
        betas = self.results["beta_HDD"].dropna().tolist()
        self.assertEqual(betas, sorted(betas, reverse=True))


# =========================================================================================
# TESTS MODÈLE — β PAR PÉRIODE
# =========================================================================================

class TestBetaParPeriode(unittest.TestCase):

    def setUp(self):
        df           = make_fake_df(n=600)
        df_panel     = preparer_panel(df)
        saison_cols  = get_colonnes_saison(df_panel)
        self.results = estimer_beta_par_periode(df_panel, saison_cols)

    def test_nb_periodes(self):
        """Le nombre de lignes doit correspondre au nombre de périodes."""
        self.assertEqual(len(self.results), len(PERIODES))

    def test_colonnes_presentes(self):
        """Le DataFrame résultat doit contenir les colonnes attendues."""
        for col in ["periode", "beta_HDD", "beta_se", "ci_low", "ci_high",
                    "r2_within", "p_value", "n"]:
            self.assertIn(col, self.results.columns)

    def test_beta_approx(self):
        """beta_HDD doit être proche de 200 pour chaque période."""
        for _, row in self.results.iterrows():
            if "erreur" not in row or pd.isna(row.get("erreur")):
                self.assertAlmostEqual(row["beta_HDD"], 200, delta=50,
                    msg=f"Période {row['periode']} : beta={row['beta_HDD']:.1f}")

    def test_ic_coherent(self):
        """ci_low doit être inférieur à ci_high."""
        ok = self.results.dropna(subset=["ci_low", "ci_high"])
        self.assertTrue((ok["ci_low"] < ok["ci_high"]).all())


# =========================================================================================
# TESTS MODÈLE — β CROISÉ
# =========================================================================================

class TestBetaCroise(unittest.TestCase):

    def setUp(self):
        df                        = make_fake_df(n=600)
        df_panel                  = preparer_panel(df)
        saison_cols               = get_colonnes_saison(df_panel)
        self.df_detail, self.df_pivot = estimer_beta_croise(df_panel, saison_cols)

    def test_pivot_index(self):
        """Le pivot doit être indexé par région."""
        self.assertEqual(self.df_pivot.index.name, "region")

    def test_pivot_colonnes(self):
        """Le pivot doit contenir toutes les périodes + Δ%."""
        for label in list(PERIODES.keys()) + ["Δ% 2016→2024"]:
            self.assertIn(label, self.df_pivot.columns)

    def test_detail_colonnes(self):
        """df_detail doit contenir region, periode et beta_HDD."""
        for col in ["region", "periode", "beta_HDD"]:
            self.assertIn(col, self.df_detail.columns)


# =========================================================================================
# TESTS DONNÉES
# =========================================================================================

class TestDonnees(unittest.TestCase):

    def setUp(self):
        self.df = make_fake_df()

    def test_pas_de_dates_futures(self):
        """Les dates ne doivent pas dépasser aujourd'hui."""
        self.assertTrue((self.df["date"] <= pd.Timestamp.today()).all())

    def test_pas_de_doublons(self):
        """Pas de doublons date + region."""
        duplicates = self.df.duplicated(subset=["date", "region"])
        self.assertFalse(duplicates.any())

    def test_consommation_positive(self):
        """La consommation doit être strictement positive."""
        self.assertTrue((self.df["consommation"] > 0).all())

    def test_hdd_non_negatif(self):
        """HDD ne doit jamais être négatif."""
        self.assertTrue((self.df["HDD"] >= 0).all())

    def test_regions_completes(self):
        """Toutes les régions du dataset fictif doivent être présentes."""
        regions_attendues = {
            "Auvergne-Rhône-Alpes", "Île-de-France", "Occitanie",
            "Bretagne", "Grand Est", "Normandie",
        }
        self.assertEqual(set(self.df["region"].unique()), regions_attendues)


# =========================================================================================
# POINT D'ENTRÉE
# =========================================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)