import os

# =========================================================================================
# CONFIGURATION DES CHEMINS
# =========================================================================================
# Racine du projet (2 niveaux au-dessus de ce fichier)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")

# Chemins des fichiers CSV
FICHIER_ECO = os.path.join(DATA_DIR, "eco2mix_2016_2024.csv")
FICHIER_METEO = os.path.join(DATA_DIR, "temperature-quotidienne-regionale.csv")
FICHIER_FINAL = os.path.join(DATA_DIR, "dataset_final_thermosensibilite.csv")

# Création automatique du dossier data s'il n'existe pas
os.makedirs(DATA_DIR, exist_ok=True)

# =========================================================================================
# CONFIGURATION DES COLONNES À RÉCUPÉRER
# =========================================================================================
# Ajoute ici les colonnes que tu veux télécharger depuis l'API Eco2Mix.
# Choix possibles : 'nucleaire', 'eolien', 'solaire', 'hydraulique', 'bioenergies', etc.
COLONNES_API_ECO = [
    'libelle_region', 
    'date', 
    'consommation',
    'nucleaire',
    'eolien',
    'solaire'
]

# =========================================================================================
# MAPPING GLOBAL (RENOMMAGE)
# =========================================================================================
# Dictionnaire utilisé pour renommer proprement les colonnes dans tout le projet
MAPPING_GLOBAL = {
    # Électricité (API -> Nom final)
    'libelle_region': 'Région',
    'date': 'Date',
    'consommation': 'Consommation',
    'nucleaire': 'Nucléaire',
    'eolien': 'Éolien',
    'solaire': 'Solaire',
    
    # Météo (Gère les variantes possibles)
    'tmoy': 'Température', 
    'temperature': 'Température', 
    'température': 'Température'
}