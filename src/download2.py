"""
Module d'acquisition des données brutes depuis l'API ODRE.
"""

import sys
import os
import urllib.parse
import pandas as pd
from tqdm import tqdm

# 🔹 Ajoute le dossier src au path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Utiliser le nom exact du fichier : Config (avec C majuscule)
from Config import COLONNES_API_ECO, FICHIER_ECO, FICHIER_METEO


def telecharger_eco2mix():
    """Télécharge et agrège les données Eco2Mix par région."""
    print("Démarrage téléchargement ÉLECTRICITÉ...")

    API_URL = (
        "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
        "eco2mix-regional-cons-def/exports/csv"
    )

    regions = [
        "Auvergne-Rhône-Alpes", "Bourgogne-Franche-Comté", "Bretagne",
        "Centre-Val de Loire", "Grand Est", "Hauts-de-France",
        "Île-de-France", "Normandie", "Nouvelle-Aquitaine",
        "Occitanie", "Pays de la Loire", "Provence-Alpes-Côte d'Azur",
    ]

    toutes_donnees = []

    for region in tqdm(regions, desc="Régions", unit="région"):
        region_encoded = urllib.parse.quote(region)
        url = (
            f"{API_URL}?lang=fr&timezone=Europe%2FParis&delimiter=%3B"
            f"&refine=libelle_region:{region_encoded}"
        )

        try:
            df = pd.read_csv(
                url,
                sep=';',
                usecols=COLONNES_API_ECO,
                low_memory=False
            )

            # Transformation de la date en datetime64 (sans changer le type)
            df['date'] = pd.to_datetime(df['date'], utc=True)\
                            .dt.tz_convert('Europe/Paris')\
                            .dt.tz_localize(None)

            # Filtrage sur la période
            df = df[(df['date'] >= '2016-01-01') & (df['date'] <= '2024-12-31')]
            df = df.dropna(subset=['consommation'])

            if not df.empty:
                toutes_donnees.append(df)
                tqdm.write(f"{region} OK")

        except Exception as e:
            tqdm.write(f"Erreur {region}: {e}")

    if toutes_donnees:
        df_final = pd.concat(toutes_donnees)
        # Agrégation quotidienne moyenne par région
        df_quotidien = df_final.groupby(['libelle_region', 'date']).mean(numeric_only=True).reset_index()
        df_quotidien.to_csv(FICHIER_ECO, index=False, sep=';')
        print(f"\nFichier enregistré : {FICHIER_ECO}")
        return df_quotidien

    return None


def telecharger_meteo():
    """Télécharge les températures moyennes quotidiennes régionales."""
    print("\nDémarrage téléchargement TEMPÉRATURE...")

    url_meteo = (
        "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
        "temperature-quotidienne-regionale/exports/csv"
        "?lang=fr&timezone=Europe%2FParis&delimiter=%3B"
    )

    try:
        print("Téléchargement en cours...", end=" ")
        df = pd.read_csv(url_meteo, sep=';')
        print("OK")

        # Conversion en datetime64
        df['date'] = pd.to_datetime(df['date'])
        df = df[(df['date'] >= '2016-01-01') & (df['date'] <= '2024-12-31')]
        df = df[['date', 'region', 'tmoy']]

        df.to_csv(FICHIER_METEO, index=False, sep=';')
        print(f"Fichier enregistré : {FICHIER_METEO}")
        return df

    except Exception as e:
        print(f"Erreur météo : {e}")
        return None


if __name__ == "__main__":
    telecharger_eco2mix()
    telecharger_meteo()