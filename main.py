"""
Point d'entrée du pipeline - Thermosensibilité Électricité France.

Orchestre les cinq étapes du pipeline Data Science :

1. Acquisition  : téléchargement Eco2Mix + météo (ignoré si déjà présent).
2. Traitement   : normalisation, fusion et enrichissement des données.
3. Visualisation: génération des graphiques de thermosensibilité.
4. Modélisation : estimation des coefficients β HDD par période et région.
5. Audit        : validation économétrique du modèle.

Usage
-----
    python main.py
"""

import os

from src.config import FICHIER_ECO, FICHIER_METEO
from src.download import telecharger_eco2mix, telecharger_meteo
from src.preprocessing import preprocess
from src.visualization import (
    plot_conso_mensuelle_regions,
    plot_conso_temp_nationale,
    plot_scatter_thermosensibilite,
)

# =============================================================================
# ORCHESTRATION DU PIPELINE
# =============================================================================

if __name__ == "__main__":
    print("Démarrage du pipeline")

    # -------------------------------------------------------------------------
    # 1. ACQUISITION
    # -------------------------------------------------------------------------

    # Téléchargement ignoré si le fichier CSV existe déjà
    if not os.path.exists(FICHIER_ECO):
        telecharger_eco2mix()
    else:
        print("Fichier Électricité déjà présent (téléchargement ignoré).")

    if not os.path.exists(FICHIER_METEO):
        telecharger_meteo()
    else:
        print("Fichier Météo déjà présent (téléchargement ignoré).")

    # -------------------------------------------------------------------------
    # 2. TRAITEMENT ET ENRICHISSEMENT
    # -------------------------------------------------------------------------

    if os.path.exists(FICHIER_ECO) and os.path.exists(FICHIER_METEO):
        df_final = preprocess()

        if df_final is not None:
            print("\nPIPELINE TERMINÉ AVEC SUCCÈS.")
            print("   Aperçu du dataset final :")
            print(df_final.head())

            # -----------------------------------------------------------------
            # 3. VISUALISATION
            # -----------------------------------------------------------------
            print("\nLancement de la visualisation...")
            plot_conso_mensuelle_regions(df_final)
            plot_conso_temp_nationale(df_final)
            plot_scatter_thermosensibilite(df_final)

            # -----------------------------------------------------------------
            # 4. MODÉLISATION
            # -----------------------------------------------------------------
            print("\nLancement de la modélisation...")
            from src.model import run_thermosensibilite
            resultats = run_thermosensibilite(df_final)

            # -----------------------------------------------------------------
            # 5. AUDIT ÉCONOMÉTRIQUE
            # -----------------------------------------------------------------
            print("\nLancement de l'audit économétrique...")
            from audit.tests_statistiques import (
                executer_test_stationnarite,
                executer_test_hausman,
                executer_test_vif,
            )

            df_panel = resultats["panel"]

            print("\n" + "="*110)
            print(f"{'AUDIT DE VALIDITÉ ÉCONOMÉTRIQUE DU MODÈLE':^110}")
            print("="*110)
            print(f"{'Indicateur':<28} | {'Objectif du Test':<30} | {'Valeur':<12} | {'Seuil':<10} | {'Verdict'}")
            print("-" * 110)

            resultats_audit = [
                executer_test_stationnarite(df_panel),
                executer_test_hausman(df_panel),
                executer_test_vif(df_panel),
            ]

            print("="*110)
            if all(resultats_audit):
                print(f"{'✅ MODÈLE GLOBAL ROBUSTE.':^110}")
            else:
                print(f"{'⚠️ ATTENTION : Des ajustements de spécification sont possibles.':^110}")
            print("="*110 + "\n")

    else:
        print(
            "\nErreur : Impossible de lancer la fusion, "
            "des fichiers sont manquants."
        )