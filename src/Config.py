"""
Configuration centrale du projet Thermosensibilité Électricité France.

Ce fichier définit :
- les chemins vers les données
- les constantes utilisées dans le projet
- les mappings de colonnes
"""

import os

# -------------------------------------------------------------------
# Chemins du projet
# -------------------------------------------------------------------

# Dossier racine du projet
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Dossier contenant les données
DATA_DIR = os.path.join(ROOT_DIR, "data")

# Création du dossier data s'il n'existe pas
os.makedirs(DATA_DIR, exist_ok=True)

# -------------------------------------------------------------------
# Fichiers de données
# -------------------------------------------------------------------

FICHIER_ECO = os.path.join(DATA_DIR, "eco2mix_2016_2024.csv")

FICHIER_METEO = os.path.join(
    DATA_DIR,
    "temperature-quotidienne-regionale.csv"
)

FICHIER_FINAL = os.path.join(
    DATA_DIR,
    "dataset_final_thermosensibilite.csv"
)

# -------------------------------------------------------------------
# Colonnes à récupérer depuis Eco2Mix
# -------------------------------------------------------------------

COLONNES_API_ECO = [
    "libelle_region",
    "date",
    "consommation",
    "nucleaire",
    "eolien",
    "solaire",
]

# -------------------------------------------------------------------
# Mapping des colonnes
# -------------------------------------------------------------------

MAPPING_GLOBAL = {

    # Eco2Mix
    "libelle_region": "region",
    "date": "date",
    "consommation": "consommation",
    "nucleaire": "nucleaire",
    "eolien": "eolien",
    "solaire": "solaire",

    # Température
    "tmoy": "temperature",
    "temperature": "temperature",
    "température": "temperature",
}