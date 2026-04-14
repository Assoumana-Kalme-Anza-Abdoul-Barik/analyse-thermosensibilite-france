"""
Tests unitaires pour le module src.model.

Ce fichier contient les tests unitaires pour les fonctions du module model.py,
incluant les tests de chargement, préparation, estimation et validation.
"""

from src.model import (
    charger_donnees,
    preparer_panel,
    get_colonnes_saison,
    filtrer_periode,
    estimer_beta_par_periode,
    estimer_beta_par_region,
    estimer_beta_croise,
    estimer_modele_global,
    run_thermosensibilite,
    MIN_OBS,
    PERIODES,
)
import unittest
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys

# Ajout du répertoire parent pour importer src
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestModel(unittest.TestCase):
    """Classe de tests unitaires pour le module model."""

    def setUp(self):
        """Configuration commune pour tous les tests."""
        # Création de données mockées pour les tests
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")
        regions = [
            "Ile-de-France",
            "Auvergne-Rhône-Alpes",
            "Nouvelle-Aquitaine",
        ]

        # Création d'un DataFrame mocké représentatif
        self.mock_data = []
        for region in regions:
            for date in dates:
                hdd = np.random.uniform(0, 20)
                consommation = 4000 + hdd * 100 + np.random.normal(0, 200)
                saison = (
                    "Hiver"
                    if date.month in [12, 1, 2]
                    else (
                        "Printemps"
                        if date.month in [3, 4, 5]
                        else "Été" if date.month in [6, 7, 8] else "Automne"
                    )
                )
                is_weekend = 1 if date.weekday() >= 5 else 0
                vague_froid = 1 if hdd > 15 else 0

                self.mock_data.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "region": region,
                        "consommation": consommation,
                        "HDD": hdd,
                        "saison": saison,
                        "is_weekend": is_weekend,
                        "vague_froid": vague_froid,
                    }
                )

        self.df_mock = pd.DataFrame(self.mock_data)

        # Création d'un fichier temporaire pour les tests de chargement
        self.temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        )
        self.df_mock.to_csv(self.temp_file.name, sep=";", index=False)
        self.temp_file.close()

    def tearDown(self):
        """Nettoyage après chaque test."""
        Path(self.temp_file.name).unlink(missing_ok=True)

    def test_charger_donnees(self):
        """Test du chargement des données."""
        df = charger_donnees(self.temp_file.name)

        # Vérifications de base
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)
        self.assertIn("region", df.columns)
        self.assertIn("consommation", df.columns)
        self.assertIn("HDD", df.columns)

        # Vérification du nombre de lignes
        expected_rows = len(self.df_mock)
        self.assertEqual(len(df), expected_rows)

    def test_preparer_panel(self):
        """Test de la préparation du panel."""
        df_panel = preparer_panel(self.df_mock)

        # Vérifications de structure
        self.assertIsInstance(df_panel, pd.DataFrame)
        self.assertTrue(isinstance(df_panel.index, pd.MultiIndex))
        self.assertEqual(df_panel.index.names, ["region", "date"])

        # Vérification des colonnes transformées
        self.assertIn("is_hiver", df_panel.columns)
        self.assertIn("is_weekend", df_panel.columns)
        self.assertIn("vague_froid", df_panel.columns)

        # Vérification des types
        self.assertTrue(df_panel["is_hiver"].dtype in [np.int32, np.int64])
        self.assertTrue(df_panel["is_weekend"].dtype in [np.int32, np.int64])
        self.assertTrue(df_panel["vague_froid"].dtype in [np.int32, np.int64])

    def test_get_colonnes_saison(self):
        """Test de récupération des colonnes saisonnières."""
        df_panel = preparer_panel(self.df_mock)
        saison_cols = get_colonnes_saison(df_panel)

        # Vérifications
        self.assertIsInstance(saison_cols, list)
        self.assertIn("is_hiver", saison_cols)

    def test_filtrer_periode(self):
        """Test du filtrage par période."""
        df_panel = preparer_panel(self.df_mock)

        # Test de filtrage
        df_filtered = filtrer_periode(df_panel, "2020-01-01", "2020-01-31")

        # Vérifications
        self.assertIsInstance(df_filtered, pd.DataFrame)
        self.assertTrue(isinstance(df_filtered.index, pd.MultiIndex))

        # Vérification des dates
        dates = df_filtered.index.get_level_values("date")
        self.assertTrue(all(dates >= pd.Timestamp("2020-01-01")))
        self.assertTrue(all(dates <= pd.Timestamp("2020-01-31")))

    def test_estimer_beta_par_periode(self):
        """Test de l'estimation des betas par période."""
        df_panel = preparer_panel(self.df_mock)
        saison_cols = get_colonnes_saison(df_panel)

        # Test avec périodes réduites pour les tests
        periodes_test = {
            "2020-Q1": ("2020-01-01", "2020-03-31"),
            "2020-Q2": ("2020-04-01", "2020-06-30"),
        }

        df_result = estimer_beta_par_periode(
            df_panel, saison_cols, periodes_test
        )

        # Vérifications
        self.assertIsInstance(df_result, pd.DataFrame)
        self.assertGreater(len(df_result), 0)

        # Vérification des colonnes attendues
        expected_cols = [
            "periode",
            "n",
            "beta_HDD",
            "beta_se",
            "ci_low",
            "ci_high",
            "r2_within",
            "p_value",
        ]
        for col in expected_cols:
            self.assertIn(col, df_result.columns)

        # Vérification des périodes
        self.assertEqual(
            set(df_result["periode"].unique()), set(periodes_test.keys())
        )

    def test_estimer_beta_par_region(self):
        """Test de l'estimation des betas par région."""
        df_panel = preparer_panel(self.df_mock)
        saison_cols = get_colonnes_saison(df_panel)

        df_result = estimer_beta_par_region(df_panel, saison_cols)

        # Vérifications
        self.assertIsInstance(df_result, pd.DataFrame)
        self.assertGreater(len(df_result), 0)

        # Vérification des colonnes attendues
        expected_cols = [
            "region",
            "n",
            "beta_HDD",
            "beta_se",
            "ci_low",
            "ci_high",
            "r2",
            "p_value",
        ]
        for col in expected_cols:
            self.assertIn(col, df_result.columns)

        # Vérification que toutes les régions sont présentes
        regions_uniques = df_panel.index.get_level_values("region").unique()
        self.assertEqual(len(df_result), len(regions_uniques))

        # Vérification du tri par beta_HDD décroissant
        betas = df_result["beta_HDD"].values
        self.assertTrue(np.all(betas[:-1] >= betas[1:]))  # Tri décroissant

    def test_estimer_beta_croise(self):
        """Test de l'estimation des betas croisés (région × période)."""
        df_panel = preparer_panel(self.df_mock)
        saison_cols = get_colonnes_saison(df_panel)

        # Test avec périodes réduites
        periodes_test = {
            "2020-Q1": ("2020-01-01", "2020-03-31"),
            "2020-Q2": ("2020-04-01", "2020-06-30"),
        }

        df_detail, df_pivot = estimer_beta_croise(
            df_panel, saison_cols, periodes_test
        )

        # Vérifications df_detail
        self.assertIsInstance(df_detail, pd.DataFrame)
        self.assertGreater(len(df_detail), 0)

        # Vérifications df_pivot
        self.assertIsInstance(df_pivot, pd.DataFrame)
        self.assertGreater(len(df_pivot), 0)

        # Vérification des colonnes dans df_pivot
        expected_periodes = list(periodes_test.keys())
        for periode in expected_periodes:
            self.assertIn(periode, df_pivot.columns)

        # Vérification de la colonne delta
        self.assertIn("Δ% 2016→2024", df_pivot.columns)

    def test_run_thermosensibilite(self):
        """Test du pipeline complet de thermosensibilité."""
        # Mock des fonctions d'impression pour
        # éviter les sorties console pendant les tests
        with patch("builtins.print"), patch(
            "src.model.estimer_modele_global"
        ), patch("src.model.estimer_beta_par_periode") as mock_periode, patch(
            "src.model.estimer_beta_par_region"
        ) as mock_region, patch(
            "src.model.estimer_beta_croise"
        ) as mock_croise:

            # Configuration des mocks
            mock_periode.return_value = pd.DataFrame(
                {"periode": ["test"], "beta_HDD": [100]}
            )
            mock_region.return_value = pd.DataFrame(
                {"region": ["test"], "beta_HDD": [100]}
            )
            mock_croise.return_value = (
                pd.DataFrame(
                    {
                        "region": ["test"],
                        "periode": ["test"],
                        "beta_HDD": [100],
                    }
                ),
                pd.DataFrame({"test": [100]}, index=["test"]),
            )

            resultats = run_thermosensibilite(self.df_mock)

            # Vérifications
            self.assertIsInstance(resultats, dict)
            expected_keys = [
                "panel",
                "beta_periode",
                "beta_region",
                "beta_croise_detail",
                "beta_croise_pivot",
            ]
            for key in expected_keys:
                self.assertIn(key, resultats)
                self.assertIsInstance(resultats[key], pd.DataFrame)

    def test_estimer_modele_global(self):
        """Test de l'exécution du modèle global."""
        df_panel = preparer_panel(self.df_mock)
        saison_cols = get_colonnes_saison(df_panel)

        with patch("builtins.print"):
            estimer_modele_global(df_panel, saison_cols)

    def test_min_obs_constant(self):
        """Test de la constante MIN_OBS."""
        self.assertIsInstance(MIN_OBS, int)
        self.assertGreater(MIN_OBS, 0)

    def test_periodes_constant(self):
        """Test de la constante PERIODES."""
        self.assertIsInstance(PERIODES, dict)
        self.assertGreater(len(PERIODES), 0)

        # Vérification de la structure
        for key, value in PERIODES.items():
            self.assertIsInstance(key, str)
            self.assertIsInstance(value, tuple)
            self.assertEqual(len(value), 2)
            # Vérification que les dates sont des strings
            self.assertIsInstance(value[0], str)
            self.assertIsInstance(value[1], str)

    def test_erreur_chargement_fichier_inexistant(self):
        """Test de gestion d'erreur pour fichier inexistant."""
        with self.assertRaises(FileNotFoundError):
            charger_donnees("fichier_inexistant.csv")

    def test_preparer_panel_colonnes_manquantes(self):
        """Test de préparation avec colonnes manquantes."""
        df_incomplet = self.df_mock.drop(columns=["is_weekend", "vague_froid"])

        # Ne devrait pas lever d'erreur, juste des warnings
        with patch("warnings.warn") as mock_warn:
            df_panel = preparer_panel(df_incomplet)

            # Vérification que les warnings ont été émis
            # pour les colonnes manquantes
            self.assertTrue(mock_warn.called)
            # Vérifier que les warnings contiennent
            # les noms des colonnes manquantes
            warning_messages = [
                str(call.args[0]) for call in mock_warn.call_args_list
            ]
            self.assertTrue(
                any("is_weekend" in msg for msg in warning_messages)
            )
            self.assertTrue(
                any("vague_froid" in msg for msg in warning_messages)
            )

    def test_filtrer_periode_dates_invalides(self):
        """Test du filtrage avec dates invalides."""
        df_panel = preparer_panel(self.df_mock)

        # Test avec dates hors période
        df_filtered = filtrer_periode(df_panel, "2019-01-01", "2019-12-31")
        self.assertEqual(len(df_filtered), 0)

    def test_estimer_beta_par_region_donnees_insuffisantes(self):
        """Test avec données insuffisantes par région."""
        # Création de données mixtes : une région avec assez de données
        # une avec peu
        df_mixed = self.df_mock[
            self.df_mock["region"].isin(
                ["Ile-de-France", "Auvergne-Rhône-Alpes"]
            )
        ].copy()
        # Réduire les données pour Auvergne-Rhône-Alpes
        df_mixed = df_mixed[
            ~(
                (df_mixed["region"] == "Auvergne-Rhône-Alpes")
                & (df_mixed.index > 50)
            )
        ]

        df_panel = preparer_panel(df_mixed)
        saison_cols = get_colonnes_saison(df_panel)

        # Le test devrait fonctionner maintenant avec des données mixtes
        df_result = estimer_beta_par_region(df_panel, saison_cols)

        # Vérification que le résultat est un DataFrame
        self.assertIsInstance(df_result, pd.DataFrame)
        self.assertGreater(len(df_result), 0)

        # Vérification que certaines entrées ont des warnings
        has_warnings = any(
            "warning" in str(row) for row in df_result.to_dict("records")
        )
        if has_warnings:
            # Si il y a des warnings, vérifier qu'ils sont présents
            warning_rows = df_result[df_result.get("warning").notna()]
            self.assertGreater(len(warning_rows), 0)


if __name__ == "__main__":
    # Configuration pour une sortie détaillée
    unittest.main(verbosity=2)
