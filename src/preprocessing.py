import pandas as pd
import unicodedata
import os
from src.config import (
    FICHIER_ECO,
    FICHIER_METEO,
    FICHIER_FINAL,
    MAPPING_GLOBAL
)


def normaliser_texte(text):
    """Enlève les accents et met en majuscule pour garantir la fusion."""
    if not isinstance(text, str):
        return str(text)
    text = unicodedata.normalize('NFD', text).encode(
        'ascii', 'ignore').decode("utf-8")
    return text.upper().strip()


def traiter_et_fusionner():
    """Charge, normalise et fusionne les données météo et électricité pour
    produire un dataset final agrégé par jour et par région."""

    print("\n🔄 Début du traitement et de la fusion...")

    if not os.path.exists(FICHIER_ECO) or not os.path.exists(FICHIER_METEO):
        print("❌ Fichiers sources manquants.")
        return None

    df_eco = pd.read_csv(FICHIER_ECO, sep=';')
    df_meteo = pd.read_csv(FICHIER_METEO, sep=';')

    df_eco.columns = [c.lower() for c in df_eco.columns]
    df_meteo.columns = [c.lower() for c in df_meteo.columns]

    mapping_lower = {k.lower(): v for k, v in MAPPING_GLOBAL.items()}

    df_eco = df_eco.rename(columns=mapping_lower)
    df_meteo = df_meteo.rename(columns=mapping_lower)

    if 'region' in df_meteo.columns:
        df_meteo = df_meteo.rename(columns={'region': 'Région'})

    for name, df in [("Electricité", df_eco), ("Météo", df_meteo)]:
        if 'Région' not in df.columns or 'Date' not in df.columns:
            print(
                f"❌ Erreur : Cols 'Région' ou 'Date' introuvables dans {name}")
            print(f"   Colonnes actuelles : {list(df.columns)}")
            return None

    for df in [df_eco, df_meteo]:
        df['Date'] = pd.to_datetime(df['Date'], utc=True).dt.tz_convert(
            'Europe/Paris').dt.tz_localize(None).dt.normalize()
        df['Région'] = df['Région'].apply(normaliser_texte)

    df_eco = df_eco.groupby(
        ['Région', 'Date'], as_index=False).mean(numeric_only=True)
    df_meteo = df_meteo.groupby(['Région', 'Date'], as_index=False)[
        'Température'].mean()

    df_final = pd.merge(df_meteo, df_eco, on=['Région', 'Date'], how='inner')

    if df_final.empty:
        print("⚠️ ALERTE : La fusion a donné 0 ligne.")
        return None

    df_final.to_csv(FICHIER_FINAL, index=False, sep=';')

    print(f"✅ FUSION : {len(df_final)} lignes "
          f"-> Sauvegardé dans {FICHIER_FINAL}")
    print(f"   Colonnes incluses : {list(df_final.columns)}")
    return df_final
