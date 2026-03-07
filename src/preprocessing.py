import pandas as pd
import unicodedata
import os
from src.config import FICHIER_ECO, FICHIER_METEO, FICHIER_FINAL, MAPPING_GLOBAL

# =========================================================================================
# FONCTION UTILITAIRE : NORMALISATION
# =========================================================================================
def normaliser_texte(text):
    """Enlève les accents et met en majuscule pour garantir la fusion."""
    if not isinstance(text, str):
        return str(text)
    text = unicodedata.normalize('NFD', text).encode('ascii', 'ignore').decode("utf-8")
    return text.upper().strip()

# =========================================================================================
# TRAITEMENT ET FUSION DES DONNÉES
# =========================================================================================
def traiter_et_fusionner():
    print("\n🔄 Début du traitement et de la fusion...")

    # 1. Chargement
    if not os.path.exists(FICHIER_ECO) or not os.path.exists(FICHIER_METEO):
        print("❌ Fichiers sources manquants.")
        return None

    df_eco = pd.read_csv(FICHIER_ECO, sep=';')
    df_meteo = pd.read_csv(FICHIER_METEO, sep=';')

    # 2. Standardisation des colonnes (tout en minuscule d'abord)
    df_eco.columns = [c.lower() for c in df_eco.columns]
    df_meteo.columns = [c.lower() for c in df_meteo.columns]

    # 3. Application du mapping dynamique
    # On force le mapping en ignorant la casse des clés
    mapping_lower = {k.lower(): v for k, v in MAPPING_GLOBAL.items()}
    
    df_eco = df_eco.rename(columns=mapping_lower)
    df_meteo = df_meteo.rename(columns=mapping_lower)

    # --- SÉCURITÉ SPÉCIFIQUE MÉTÉO ---
    # Si après le mapping 'region' (minuscule) est toujours là, on le force en 'Région'
    if 'region' in df_meteo.columns:
        df_meteo = df_meteo.rename(columns={'region': 'Région'})

    # 4. Sécurité : Vérification finale
    for name, df in [("Electricité", df_eco), ("Météo", df_meteo)]:
        if 'Région' not in df.columns or 'Date' not in df.columns:
            print(f"❌ Erreur : Colonnes 'Région' ou 'Date' introuvables dans {name}")
            print(f"   Colonnes actuelles : {list(df.columns)}")
            return None

    # 5. Normalisation (Dates & Régions)
    for df in [df_eco, df_meteo]:
        df['Date'] = pd.to_datetime(df['Date'], utc=True).dt.tz_convert('Europe/Paris').dt.tz_localize(None).dt.normalize()
        df['Région'] = df['Région'].apply(normaliser_texte)

    # 6. Agrégation des doublons éventuels
    df_eco = df_eco.groupby(['Région', 'Date'], as_index=False).mean(numeric_only=True)
    df_meteo = df_meteo.groupby(['Région', 'Date'], as_index=False)['Température'].mean()

    # 7. Fusion Inner Join
    df_final = pd.merge(df_meteo, df_eco, on=['Région', 'Date'], how='inner')

    # 8. Sauvegarde
    if df_final.empty:
        print("⚠️ ALERTE : La fusion a donné 0 ligne.")
        return None
    
    df_final.to_csv(FICHIER_FINAL, index=False, sep=';')
    
    print(f"✅ RÉSULTAT FUSION : {len(df_final)} lignes -> Sauvegardé dans {FICHIER_FINAL}")
    print(f"   Colonnes incluses : {list(df_final.columns)}")
    return df_final