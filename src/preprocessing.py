"""
Module de prétraitement, fusion et enrichissement des données brutes.

Charge les CSV produits par ``src.download``, normalise les colonnes
et les noms de regions, joint les données Eco2Mix et météo en un
dataset journalier unique par region, puis calcule des variables
supplémentaires utiles à l'analyse de thermosensibilité.

Le fichier résultant est écrit dans ``FICHIER_FINAL`` (séparateur ';').
"""

import os
import unicodedata

import numpy as np
import pandas as pd

from src.config import (
    FICHIER_ECO,
    FICHIER_METEO,
    FICHIER_FINAL,
    MAPPING_GLOBAL,
)


def normaliser_texte(text):
    """Supprime les accents et met en majuscule pour garantir la fusion.

    Permet de comparer les noms de regions de manière insensible à la
    casse et aux variantes accentuées, quelle que soit la source.

    Parameters
    ----------
    text : str or any
        Valeur à normaliser. Les non-chaînes sont d'abord converties
        en ``str``.

    Returns
    -------
    str
        Chaîne sans accents, en majuscules, dépourvue d'espaces en
        tête et en queue.

    Examples
    --------
    >>> normaliser_texte("Île-de-France")
    'ILE-DE-FRANCE'
    >>> normaliser_texte("Auvergne-Rhône-Alpes")
    'AUVERGNE-RHONE-ALPES'
    """
    if not isinstance(text, str):
        return str(text)

    # Décomposition NFD : sépare les caractères de base de leurs diacritiques
    text = (
        unicodedata.normalize("NFD", text)
        .encode("ascii", "ignore")
        .decode("utf-8")
    )

    return text.upper().strip()


def compute_hdd(temp: pd.Series, base: float = 15.0) -> pd.Series:
    """Calcule les Heating Degree Days (HDD)."""
    return np.maximum(0, base - temp)


def load_data():
    """Charge, normalise et fusionne les données météo et électricité.

    Étapes du traitement :

    1. Lecture des CSV Eco2Mix (``FICHIER_ECO``) et météo
       (``FICHIER_METEO``).
    2. Uniformisation des noms de colonnes (minuscules).
    3. Renommage via ``MAPPING_GLOBAL`` vers les noms normalisés.
    4. Conversion des dates en datetime (fuseau Europe/Paris).
    5. Normalisation des noms de regions (sans accents, majuscules).
    6. Agrégation journalière (moyenne) pour chaque source.
    7. Jointure interne sur ['region', 'date'].

    Returns
    -------
    pandas.DataFrame or None
        Dataset fusionné (une ligne par region × jour), ou ``None`` si
        les fichiers sources manquent ou si la jointure produit 0 ligne.
    """
    print("\nDébut du traitement et de la fusion...")

    # Vérification préalable de la présence des fichiers sources
    if not os.path.exists(FICHIER_ECO) or not os.path.exists(FICHIER_METEO):
        print("Fichiers sources manquants.")
        return None

    # Lecture des données brutes
    df_eco = pd.read_csv(FICHIER_ECO, sep=";")
    df_meteo = pd.read_csv(FICHIER_METEO, sep=";")

    # Uniformisation des noms de colonnes en minuscules
    df_eco.columns = [c.lower() for c in df_eco.columns]
    df_meteo.columns = [c.lower() for c in df_meteo.columns]

    # Renommage vers les noms normalisés définis dans MAPPING_GLOBAL
    mapping_lower = {k.lower(): v for k, v in MAPPING_GLOBAL.items()}
    df_eco = df_eco.rename(columns=mapping_lower)
    df_meteo = df_meteo.rename(columns=mapping_lower)

    # Contrôle d'intégrité : colonnes clés obligatoires dans chaque source
    for name, df in [("Electricité", df_eco), ("Météo", df_meteo)]:
        if "region" not in df.columns or "date" not in df.columns:
            print(f"Erreur : Cols 'region' ou 'date' introuvables dans {name}")
            print(f"   Colonnes actuelles : {list(df.columns)}")
            return None

    # Conversion des dates source par source
    df_eco["date"] = (
        pd.to_datetime(df_eco["date"], utc=True)
        .dt.tz_convert("Europe/Paris")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    df_meteo["date"] = pd.to_datetime(df_meteo["date"]).dt.normalize()

    # Normalisation des noms de regions
    df_eco["region"] = df_eco["region"].apply(normaliser_texte)
    df_meteo["region"] = df_meteo["region"].apply(normaliser_texte)

    # Agrégation journalière : moyenne de toutes les colonnes numériques
    df_eco = df_eco.groupby(["region", "date"], as_index=False).mean(
        numeric_only=True
    )

    # Pour la météo, on n'agrège que la colonne temperature
    df_meteo = df_meteo.groupby(["region", "date"], as_index=False)[
        "temperature"
    ].mean()

    # Jointure interne : seules les paires (region, date) présentes
    # dans les deux sources sont conservées
    df_final = pd.merge(df_meteo, df_eco, on=["region", "date"], how="inner")

    if df_final.empty:
        print("ALERTE : La fusion a donné 0 ligne.")
        return None

    print(f"FUSION : {len(df_final)} lignes")
    print(f"   Colonnes fusionnées : {list(df_final.columns)}")

    return df_final


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les variables dérivées nécessaires à l'analyse."""
    if df is None:
        return None

    df = df.copy()

    # Nettoyage minimal avant enrichissement
    df = df.dropna(subset=["temperature", "consommation"])

    # Indicateur de besoin de chauffage
    df["HDD"] = compute_hdd(df["temperature"])

    # Variables calendaires
    df["annee"] = df["date"].dt.year
    df["mois"] = df["date"].dt.month
    df["jour_semaine"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["jour_semaine"] >= 5

    # Saison météorologique
    df["saison"] = df["mois"].map(
        {
            12: "Hiver",
            1: "Hiver",
            2: "Hiver",
            3: "Printemps",
            4: "Printemps",
            5: "Printemps",
            6: "Été",
            7: "Été",
            8: "Été",
            9: "Automne",
            10: "Automne",
            11: "Automne",
        }
    )

    return df


def detect_vagues_froid(
    df: pd.DataFrame,
    seuil: float = 5,
    duree_min: int = 3,
) -> pd.DataFrame:
    """Détecte les vagues de froid par région."""
    if df is None:
        return None

    df = df.copy()
    df["vague_froid"] = False

    for region in df["region"].dropna().unique():
        mask = df["region"] == region
        sub = df.loc[mask].sort_values("date").copy()
        cold = sub["temperature"] < seuil

        # Identifie les séquences consécutives de jours froids
        grp = (cold != cold.shift()).cumsum()

        for _, group in sub.groupby(grp):
            if (
                group["temperature"].iloc[0] < seuil
                and len(group) >= duree_min
            ):
                df.loc[group.index, "vague_froid"] = True

    return df


def traiter_et_fusionner():
    """Charge, normalise, fusionne et sauvegarde le dataset brut fusionné."""
    df_final = load_data()

    if df_final is None:
        return None

    df_final.to_csv(FICHIER_FINAL, index=False, sep=";")
    print(f"   Dataset fusionné sauvegardé dans {FICHIER_FINAL}")

    return df_final


def preprocess():
    """Exécute le pipeline complet de prétraitement enrichi."""
    df = load_data()
    df = enrich(df)
    df = detect_vagues_froid(df)

    if df is None:
        return None

    df.to_csv(FICHIER_FINAL, index=False, sep=";")
    print(f"Dataset enrichi prêt : {FICHIER_FINAL}")

    return df


if __name__ == "__main__":
    df = preprocess()

    if df is not None:
        print(df.head())
