"""
Module de prétraitement et fusion des données brutes.

Charge les CSV produits par ``src.download``, normalise les colonnes
et les noms de regions, puis joint les données Eco2Mix et météo en un
dataset journalier unique par region.

Le fichier résultant est écrit dans ``FICHIER_FINAL`` (séparateur ';').
"""

import os
import unicodedata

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
    text = unicodedata.normalize('NFD', text).encode(
        'ascii', 'ignore').decode("utf-8")

    return text.upper().strip()


def traiter_et_fusionner():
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
    8. Sauvegarde du dataset final dans ``FICHIER_FINAL``.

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
    df_eco = pd.read_csv(FICHIER_ECO, sep=';')
    df_meteo = pd.read_csv(FICHIER_METEO, sep=';')

    # Uniformisation des noms de colonnes en minuscules
    df_eco.columns = [c.lower() for c in df_eco.columns]
    df_meteo.columns = [c.lower() for c in df_meteo.columns]

    # Renommage vers les noms normalisés définis dans MAPPING_GLOBAL
    mapping_lower = {k.lower(): v for k, v in MAPPING_GLOBAL.items()}
    df_eco = df_eco.rename(columns=mapping_lower)
    df_meteo = df_meteo.rename(columns=mapping_lower)

    # Contrôle d'intégrité : colonnes clés obligatoires dans chaque source
    for name, df in [("Electricité", df_eco), ("Météo", df_meteo)]:
        if 'region' not in df.columns or 'date' not in df.columns:
            print(
                f"Erreur : Cols 'region' ou 'date' introuvables dans {name}")
            print(f"   Colonnes actuelles : {list(df.columns)}")
            return None

    # Conversion des dates et normalisation des regions pour les deux sources
    for df in [df_eco, df_meteo]:
        df['date'] = pd.to_datetime(df['date'], utc=True).dt.tz_convert(
            'Europe/Paris').dt.tz_localize(None).dt.normalize()
        df['region'] = df['region'].apply(normaliser_texte)

    # Agrégation journalière : moyenne de toutes les colonnes numériques
    df_eco = df_eco.groupby(
        ['region', 'date'], as_index=False).mean(numeric_only=True)

    # Pour la météo, on n'agrège que la colonne temperature
    df_meteo = df_meteo.groupby(['region', 'date'], as_index=False)[
        'temperature'].mean()

    # Jointure interne : seules les paires (region, date) présentes
    # dans les deux sources sont conservées
    df_final = pd.merge(df_meteo, df_eco, on=['region', 'date'], how='inner')

    if df_final.empty:
        print("ALERTE : La fusion a donné 0 ligne.")
        return None

    # Sauvegarde du dataset final
    df_final.to_csv(FICHIER_FINAL, index=False, sep=';')

    print(f"FUSION : {len(df_final)} lignes "
          f"-> Sauvegardé dans {FICHIER_FINAL}")
    print(f"   Colonnes incluses : {list(df_final.columns)}")

    return df_final
