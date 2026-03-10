"""
Point d'entrée du pipeline - Thermosensibilité Électricité France.

Orchestre les trois étapes du pipeline Data Science :

1. Acquisition  : téléchargement Eco2Mix + météo (ignoré si déjà présent).
2. Traitement   : normalisation et fusion des deux sources de données.
3. Visualisation: génération des graphiques de thermosensibilité.

Usage
-----
    python main.py
"""

import os

from src.config import FICHIER_ECO, FICHIER_METEO
from src.download import telecharger_eco2mix, telecharger_meteo
from src.preprocessing import traiter_et_fusionner
from src.visualization import visualiser_thermosensibilite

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
    # 2. TRAITEMENT ET FUSION
    # -------------------------------------------------------------------------

    if os.path.exists(FICHIER_ECO) and os.path.exists(FICHIER_METEO):
        df_final = traiter_et_fusionner()

        if df_final is not None:
            print("\nPIPELINE TERMINÉ AVEC SUCCÈS.")
            print("   Aperçu du dataset final :")
            print(df_final.head())

            # -----------------------------------------------------------------
            # 3. VISUALISATION
            # -----------------------------------------------------------------
            print("\nLancement de la visualisation...")
            visualiser_thermosensibilite(df_final)

    else:
        print(
            "\nErreur : Impossible de lancer la fusion, "
            "des fichiers sont manquants."
        )
