"""
Module d'acquisition des données brutes depuis l'API ODRE.

Fournit deux fonctions de téléchargement :

- ``telecharger_eco2mix`` : consommation électrique régionale (2016-2024)
  depuis le dataset Eco2Mix définitif.
- ``telecharger_meteo`` : températures moyennes quotidiennes régionales
  pour la même période.

Les fichiers téléchargés sont sauvegardés en CSV (séparateur ';') dans
le répertoire ``data/``.
"""

import urllib.parse

import pandas as pd
from tqdm import tqdm

from src.config import COLONNES_API_ECO, FICHIER_ECO, FICHIER_METEO


def telecharger_eco2mix():
    """Télécharge et agrège les données Eco2Mix par région.

    Interroge l'export CSV de l'API ODRE pour chacune des 12 régions
    métropolitaines, filtre sur la période 2016-2024, supprime les
    lignes sans consommation renseignée, puis agrège à la journée
    (moyenne des valeurs numériques).

    Une barre de progression tqdm indique l'avancement région par région.
    Le résultat est sauvegardé dans ``FICHIER_ECO`` (séparateur ';').

    Returns
    -------
    pandas.DataFrame or None
        DataFrame quotidien par région avec les colonnes définies dans
        ``COLONNES_API_ECO``, ou ``None`` si aucune donnée n'a pu être
        récupérée.
    """
    print("Démarrage téléchargement ÉLECTRICITÉ...")

    API_URL = (
        "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
        "eco2mix-regional-cons-def/exports/csv"
    )

    # Les 12 régions couvertes par Eco2Mix définitif (Corse exclue)
    regions = [
        "Auvergne-Rhône-Alpes",
        "Bourgogne-Franche-Comté",
        "Bretagne",
        "Centre-Val de Loire",
        "Grand Est",
        "Hauts-de-France",
        "Île-de-France",
        "Normandie",
        "Nouvelle-Aquitaine",
        "Occitanie",
        "Pays de la Loire",
        "Provence-Alpes-Côte d'Azur",
    ]

    toutes_donnees = []

    # tqdm affiche la progression sur 12 régions ; tqdm.write() est utilisé
    # pour les messages d'état afin de ne pas interrompre la barre.
    for region in tqdm(regions, desc="Régions", unit="région"):
        # Encodage URL pour gérer les caractères spéciaux (accents, tirets)
        region_encoded = urllib.parse.quote(region)
        url = (
            f"{API_URL}?lang=fr&timezone=Europe%2FParis&delimiter=%3B"
            f"&refine=libelle_region:{region_encoded}"
        )
        try:
            df = pd.read_csv(
                url, sep=";", usecols=COLONNES_API_ECO, low_memory=False
            )

            # Conversion en heure locale Paris, puis suppression du fuseau
            df["date"] = (
                pd.to_datetime(df["date"], utc=True)
                .dt.tz_convert("Europe/Paris")
                .dt.tz_localize(None)
            )

            # Filtrage sur la fenêtre temporelle cible
            df = df[
                (df["date"] >= "2016-01-01") & (df["date"] <= "2024-12-31")
            ]

            # Suppression des lignes sans consommation renseignée
            df = df.dropna(subset=["consommation"])

            if not df.empty:
                toutes_donnees.append(df)
                tqdm.write(f" {region} OK")

        except Exception as e:
            tqdm.write(f" Erreur {region}: {e}")

    if toutes_donnees:
        # Concaténation de toutes les régions en un seul DataFrame
        df_final = pd.concat(toutes_donnees)

        # Agrégation journalière : une ligne par (région, date)
        df_quotidien = (
            df_final.groupby(["libelle_region", "date"])
            .mean(numeric_only=True)
            .reset_index()
        )

        df_quotidien.to_csv(FICHIER_ECO, index=False, sep=";")
        return df_quotidien

    return None


def telecharger_meteo():
    """Télécharge les températures moyennes quotidiennes régionales.

    Interroge l'export CSV de l'API ODRE pour le dataset
    ``temperature-quotidienne-regionale``, filtre sur la période
    2016-2024 et ne conserve que les colonnes utiles (date, region,
    tmoy).

    Le résultat est sauvegardé dans ``FICHIER_METEO`` (séparateur ';').

    Returns
    -------
    pandas.DataFrame or None
        DataFrame avec colonnes ['date', 'region', 'tmoy'], ou ``None``
        en cas d'erreur lors du téléchargement.
    """
    print("\nDémarrage téléchargement TEMPÉRATURE...")

    url_meteo = (
        "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
        "temperature-quotidienne-regionale/exports/csv"
        "?lang=fr&timezone=Europe%2FParis&delimiter=%3B"
    )

    try:
        # Fichier unique : la barre de progression tqdm n'est pas applicable ;
        # un message console suffit pour indiquer l'état du téléchargement.
        print("   Téléchargement en cours...", end=" ", flush=True)
        df = pd.read_csv(url_meteo, sep=";")
        print("OK")

        # Conversion en datetime et filtrage temporel
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["date"] >= "2016-01-01") & (df["date"] <= "2024-12-31")]

        # Conservation des seules colonnes utiles pour la modélisation
        df = df[["date", "region", "tmoy"]]

        df.to_csv(FICHIER_METEO, index=False, sep=";")
        return df

    except Exception as e:
        print(f"Erreur météo : {e}")
        return None
