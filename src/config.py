"""
Configuration centrale du projet Thermosensibilité Électricité France.

Définit les chemins de fichiers et les constantes partagées par tous
les modules du pipeline (téléchargement, prétraitement, visualisation).
"""

import os

# ---------------------------------------------------------------------------
# Chemins du projet
# ---------------------------------------------------------------------------

# Répertoire racine (parent de src/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Répertoire de stockage des données brutes et traitées
DATA_DIR = os.path.join(ROOT_DIR, "data")

# Fichiers produits à chaque étape du pipeline
FICHIER_ECO = os.path.join(DATA_DIR, "eco2mix_2016_2024.csv")
FICHIER_METEO = os.path.join(
    DATA_DIR, "temperature-quotidienne-regionale.csv"
)
FICHIER_FINAL = os.path.join(DATA_DIR, "dataset_final_thermosensibilite.csv")

# Création du répertoire data/ s'il n'existe pas encore
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Paramètres API Eco2Mix
# ---------------------------------------------------------------------------

# Colonnes à extraire lors du téléchargement de l'export CSV Eco2Mix
COLONNES_API_ECO = [
    'libelle_region',
    'date',
    'consommation',
    'nucleaire',
    'eolien',
    'solaire',
]

# ---------------------------------------------------------------------------
# Mapping des noms de colonnes brutes → noms normalisés du projet
# ---------------------------------------------------------------------------

# Utilisé par preprocessing.py pour unifier les colonnes issues de sources
# différentes (Eco2Mix API et température quotidienne régionale).
# Convention : toutes les valeurs cibles sont en minuscules sans accents
# afin de garantir des noms de colonnes homogènes dans le dataset final.
MAPPING_GLOBAL = {
    'libelle_region': 'region',
    'date': 'date',
    'consommation': 'consommation',
    'nucleaire': 'nucleaire',
    'eolien': 'eolien',
    'solaire': 'solaire',

    # Champ température : plusieurs variantes possibles selon la source
    'tmoy': 'temperature',
    'temperature': 'temperature',
    'température': 'temperature',
}
