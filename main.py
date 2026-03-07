import os
from src.config import FICHIER_ECO, FICHIER_METEO
from src.download import telecharger_eco2mix, telecharger_meteo
from src.preprocessing import traiter_et_fusionner

# =========================================================================================
# ORCHESTRATION DU PIPELINE
# =========================================================================================
if __name__ == "__main__":
    print("🚀 Démarrage du pipeline Data Science")

    # 1. ACQUISITION (Si les fichiers n'existent pas déjà)
    # RAPPEL : Pour voir les nouvelles colonnes (Nucléaire, etc.), 
    # supprime manuellement 'data/eco2mix_2016_2024.csv' avant de lancer.
    if not os.path.exists(FICHIER_ECO):
        telecharger_eco2mix()
    else:
        print("⚡ Fichier Électricité déjà présent (téléchargement ignoré).")
    
    if not os.path.exists(FICHIER_METEO):
        telecharger_meteo()
    else:
        print("🌡️ Fichier Météo déjà présent (téléchargement ignoré).")

    # 2. TRAITEMENT ET FUSION
    if os.path.exists(FICHIER_ECO) and os.path.exists(FICHIER_METEO):
        df_final = traiter_et_fusionner()
        
        if df_final is not None:
            print("\n✅ PIPELINE TERMINÉ AVEC SUCCÈS.")
            print("   Aperçu du dataset final :")
            print(df_final.head())
    else:
        print("\n❌ Erreur : Impossible de lancer la fusion, des fichiers sont manquants.")