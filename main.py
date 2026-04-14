"""
Point d'entrée du pipeline - Thermosensibilité Électricité France.

Orchestre les étapes du pipeline Data Science :

1. Acquisition
2. Traitement
3. Visualisation exploratoire
4. Modélisation
5. Audit économétrique
6. Sauvegarde des résultats
7. Visualisation Modèle
8. Carte Interactive

Usage
-----
    python main.py
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
from pathlib import Path

from src.Carte_Graphique import (
    FICHIER_SORTIE,
    construire_carte,
    charger_donnees,
)

from src.config import FICHIER_ECO, FICHIER_METEO
from src.download import telecharger_eco2mix, telecharger_meteo
from src.preprocessing import preprocess
from src.model import run_thermosensibilite

from src.visualization import (
    plot_all_exploratory,
    plot_all_modelisation,
)

from audit.tests_statistiques import (
    executer_test_stationnarite,
    executer_test_hausman,
    executer_test_vif,
)

# =============================================================================
# 1. ACQUISITION
# =============================================================================


def acquisition():
    print("\n==> Acquisition des données...")

    if not os.path.exists(FICHIER_ECO):
        telecharger_eco2mix()
    else:
        print("Fichier Électricité déjà présent.")

    if not os.path.exists(FICHIER_METEO):
        telecharger_meteo()
    else:
        print("Fichier Météo déjà présent.")


# =============================================================================
# 2. PREPROCESSING
# =============================================================================


def traitement():
    print("\n==> Préprocessing des données...")

    df = preprocess()
    df = df.dropna(subset=["consommation", "temperature", "HDD"])

    print("Préprocessing terminé.")
    return df


# =============================================================================
# 3. VISUALISATION EXPLORATOIRE
# =============================================================================


def visualisation_exploratoire(df):
    print("\n==> Analyse exploratoire...")
    plot_all_exploratory(df)


# =============================================================================
# 4. MODÉLISATION
# =============================================================================


def modelisation(df):
    print("\n==> Modélisation...")
    resultats = run_thermosensibilite(df)
    return resultats


# =============================================================================
# 5. AUDIT ÉCONOMÉTRIQUE
# =============================================================================


def audit_modele(df_panel):
    print("\n==> Audit économétrique...")

    print("\n" + "=" * 100)
    print(f"{'AUDIT DE VALIDITÉ ÉCONOMÉTRIQUE':^100}")
    print("=" * 100)

    resultats = [
        executer_test_stationnarite(df_panel),
        executer_test_hausman(df_panel),
        executer_test_vif(df_panel),
    ]

    print("=" * 100)
    if all(resultats):
        print(f"{'✅ MODÈLE ROBUSTE':^100}")
    else:
        print(f"{'⚠️ Ajustements possibles':^100}")
    print("=" * 100)


# =============================================================================
# 6. SAUVEGARDE
# =============================================================================


def sauvegarde(resultats):
    print("\n==> Sauvegarde des résultats...")

    Path("data").mkdir(exist_ok=True)

    resultats["beta_periode"].to_csv(
        "data/beta_periode.csv", sep=";", index=False
    )
    resultats["beta_region"].to_csv(
        "data/beta_region.csv", sep=";", index=False
    )
    resultats["beta_croise_pivot"].reset_index().to_csv(
        "data/beta_croise.csv", sep=";", index=False
    )

    print("Résultats sauvegardés.")


# =============================================================================
# 7. VISUALISATION MODÈLE
# =============================================================================


def visualisation_modelisation(df, resultats):
    print("\n==> Visualisation des résultats...")

    plot_all_modelisation(
        df=df,
        df_beta_periode=resultats["beta_periode"],
        df_beta_region=resultats["beta_region"],
        df_beta_croise_pivot=resultats["beta_croise_pivot"],
    )


# =============================================================================
# 8. CARTE GRAPHIQUE DES RÉGIONS
# =============================================================================


def generation_carte():
    print("\n==> Génération de la carte interactive...")
    print("=" * 60)
    print("GENERATION CARTE THERMOSENSIBILITE")
    print("=" * 60)

    df_region, df_periode, df_croise = charger_donnees()
    carte = construire_carte(df_region, df_periode, df_croise)
    carte.save(FICHIER_SORTIE)

    print(f"\n[OK] Carte générée → {FICHIER_SORTIE}")
    print("     Ouvrez ce fichier dans votre navigateur.")


# =============================================================================
# MAIN PIPELINE
# =============================================================================


def main():
    print("🚀 Démarrage du pipeline")

    acquisition()

    if not (os.path.exists(FICHIER_ECO) and os.path.exists(FICHIER_METEO)):
        print("❌ Données manquantes.")
        return

    df = traitement()

    visualisation_exploratoire(df)

    resultats = modelisation(df)

    audit_modele(resultats["panel"])

    sauvegarde(resultats)

    visualisation_modelisation(df, resultats)

    generation_carte()

    print("\n✅ Pipeline terminé avec succès.")


# =============================================================================
# EXECUTION
# =============================================================================


if __name__ == "__main__":
    main()
