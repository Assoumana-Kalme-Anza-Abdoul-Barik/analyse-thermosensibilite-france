"""
preprocessing.py
Prépare et enrichit le dataset final pour l'analyse de la thermosensibilité.
"""

import pandas as pd
import numpy as np
from .Config import FICHIER_ECO, FICHIER_METEO, FICHIER_FINAL

# -------------------------------
# 1️⃣ HDD
# -------------------------------
def compute_hdd(temp: pd.Series, base: float = 15.0) -> pd.Series:
    return np.maximum(0, base - temp)


# -------------------------------
# 2️⃣ Chargement + fusion (si pas déjà fait ailleurs)
# -------------------------------
def load_data():
    eco = pd.read_csv(FICHIER_ECO, sep=';')
    meteo = pd.read_csv(FICHIER_METEO, sep=';')

    eco['date'] = pd.to_datetime(eco['date'], utc=True)\
        .dt.tz_convert('Europe/Paris')\
        .dt.tz_localize(None)\
        .dt.normalize()

    meteo['date'] = pd.to_datetime(meteo['date']).dt.normalize()

    meteo.rename(columns={'tmoy': 'temperature'}, inplace=True)
    eco.rename(columns={'libelle_region': 'region'}, inplace=True)

    df = pd.merge(eco, meteo, on=['date', 'region'], how='inner')
    return df


# -------------------------------
# 3️⃣ Enrichissement
# -------------------------------
def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Nettoyage
    df = df.dropna(subset=["temperature", "consommation"])

    # HDD
    df["HDD"] = compute_hdd(df["temperature"])

    # Temps
    df["annee"] = df["date"].dt.year
    df["mois"] = df["date"].dt.month
    df["jour_semaine"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["jour_semaine"] >= 5

    # Saison
    df["saison"] = df["mois"].map({
        12: "Hiver", 1: "Hiver", 2: "Hiver",
        3: "Printemps", 4: "Printemps", 5: "Printemps",
        6: "Été", 7: "Été", 8: "Été",
        9: "Automne", 10: "Automne", 11: "Automne"
    })

    return df


# -------------------------------
# 4️⃣ Vagues de froid (version optimisée)
# -------------------------------
def detect_vagues_froid(df: pd.DataFrame, seuil=5, duree_min=3) -> pd.DataFrame:
    df = df.copy()
    df["vague_froid"] = False

    for region in df["region"].unique():
        mask = df["region"] == region

        sub = df.loc[mask].sort_values("date").copy()
        cold = sub["temperature"] < seuil

        # groupes de séquences consécutives
        grp = (cold != cold.shift()).cumsum()

        for _, g in sub.groupby(grp):
            if g["temperature"].iloc[0] < seuil and len(g) >= duree_min:
                df.loc[g.index, "vague_froid"] = True

    return df


# -------------------------------
# 5️⃣ Pipeline complet
# -------------------------------
def preprocess():
    df = load_data()
    df = enrich(df)
    df = detect_vagues_froid(df)

    df.to_csv(FICHIER_FINAL, index=False, sep=';')
    print(f"Dataset enrichi prêt : {FICHIER_FINAL}")

    return df


if __name__ == "__main__":
    df = preprocess()
    print(df.head())
