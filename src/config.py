import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")

FICHIER_ECO = os.path.join(DATA_DIR, "eco2mix_2016_2024.csv")
FICHIER_METEO = os.path.join(DATA_DIR, "temperature-quotidienne-regionale.csv")
FICHIER_FINAL = os.path.join(DATA_DIR, "dataset_final_thermosensibilite.csv")

os.makedirs(DATA_DIR, exist_ok=True)

COLONNES_API_ECO = [
    'libelle_region',
    'date',
    'consommation',
    'nucleaire',
    'eolien',
    'solaire'
]

MAPPING_GLOBAL = {
    'libelle_region': 'Région',
    'date': 'Date',
    'consommation': 'Consommation',
    'nucleaire': 'Nucléaire',
    'eolien': 'Éolien',
    'solaire': 'Solaire',

    'tmoy': 'Température',
    'temperature': 'Température',
    'température': 'Température'
}
