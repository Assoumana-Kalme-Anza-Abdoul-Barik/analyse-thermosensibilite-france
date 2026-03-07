import pandas as pd
import urllib.parse
import os
import unicodedata

# =========================================================================================
# CONFIGURATION
# =========================================================================================
# 1. On repère le dossier où se trouve le script (c'est le dossier 'src')
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. On remonte d'un étage pour trouver la racine du projet (le dossier parent de 'src')
ROOT_DIR = os.path.dirname(CURRENT_DIR)

# 3. On pointe vers le dossier data situé à la racine
DATA_DIR = os.path.join(ROOT_DIR, "data")

# 4. On définit les chemins complets
FICHIER_ECO = os.path.join(DATA_DIR, "eco2mix_2016_2024.csv")
FICHIER_METEO = os.path.join(DATA_DIR, "temperature-quotidienne-regionale.csv")
FICHIER_FINAL = os.path.join(DATA_DIR, "dataset_final_thermosensibilite.csv")

# Création du dossier data s'il n'existe pas
os.makedirs(DATA_DIR, exist_ok=True)

print(f"📂 Dossier de travail (Racine/data) : {DATA_DIR}")

# =========================================================================================
# FONCTION UTILITAIRE : NORMALISATION DES TEXTES
# =========================================================================================
def normaliser_texte(text):
    """Enlève les accents et met en majuscule pour garantir la fusion."""
    if not isinstance(text, str):
        return str(text)
    # Normalisation Unicode (transforme 'é' en 'e' + accent séparé, puis on garde 'e')
    text = unicodedata.normalize('NFD', text).encode('ascii', 'ignore').decode("utf-8")
    return text.upper().strip()

# =========================================================================================
# 1. TÉLÉCHARGEMENT ÉLECTRICITÉ
# =========================================================================================
def telecharger_eco2mix():
    print("⚡ Démarrage téléchargement ÉLECTRICITÉ...")
    API_URL = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-regional-cons-def/exports/csv"
    regions = [
        "Auvergne-Rhône-Alpes", "Bourgogne-Franche-Comté", "Bretagne", 
        "Centre-Val de Loire", "Grand Est", "Hauts-de-France", 
        "Île-de-France", "Normandie", "Nouvelle-Aquitaine", 
        "Occitanie", "Pays de la Loire", "Provence-Alpes-Côte d'Azur"
    ]
    
    toutes_donnees = []
    for region in regions:
        region_encoded = urllib.parse.quote(region)
        url = f"{API_URL}?lang=fr&timezone=Europe%2FParis&delimiter=%3B&refine=libelle_region:{region_encoded}"
        try:
            df = pd.read_csv(url, sep=';', usecols=['libelle_region', 'date', 'consommation'])
            df['date'] = pd.to_datetime(df['date'], utc=True).dt.tz_convert('Europe/Paris').dt.tz_localize(None)
            df = df[(df['date'] >= '2016-01-01') & (df['date'] <= '2024-12-31')]
            df = df.dropna(subset=['consommation'])
            if not df.empty:
                toutes_donnees.append(df)
                print(f"   ✅ {region} OK")
        except Exception as e:
            print(f"   ❌ Erreur {region}: {e}")

    if toutes_donnees:
        df_final = pd.concat(toutes_donnees)
        df_quotidien = df_final.groupby(['libelle_region', 'date'])['consommation'].mean().reset_index()
        # Renommage standard
        df_quotidien = df_quotidien.rename(columns={'libelle_region': 'Région', 'date': 'Date', 'consommation': 'Consommation'})
        df_quotidien.to_csv(FICHIER_ECO, index=False, sep=';')
        return df_quotidien
    return None

# =========================================================================================
# 2. TÉLÉCHARGEMENT MÉTÉO
# =========================================================================================
def telecharger_meteo():
    print("\n🌡️ Démarrage téléchargement TEMPÉRATURE...")
    url_meteo = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/temperature-quotidienne-regionale/exports/csv?lang=fr&timezone=Europe%2FParis&delimiter=%3B"
    try:
        df = pd.read_csv(url_meteo, sep=';')
        df['date'] = pd.to_datetime(df['date'])
        df = df[(df['date'] >= '2016-01-01') & (df['date'] <= '2024-12-31')]
        df = df[['date', 'region', 'tmoy']]
        # Renommage standard
        df = df.rename(columns={'region': 'Région', 'date': 'Date', 'tmoy': 'Température'})
        df.to_csv(FICHIER_METEO, index=False, sep=';')
        return df
    except Exception as e:
        print(f"❌ Erreur météo : {e}")
        return None

# =========================================================================================
# 3. FUSION ROBUSTE (C'est ici que j'ai tout corrigé)
# =========================================================================================
def traiter_et_fusionner(chemin_eco, chemin_meteo):
    print("\n🔄 Début du traitement et de la normalisation...")

    # A. CHARGEMENT
    df_eco = pd.read_csv(chemin_eco, sep=';')
    df_meteo = pd.read_csv(chemin_meteo, sep=';')

    # B. UNIFICATION DES NOMS DE COLONNES
    # On met tout en minuscule pour trouver les colonnes peu importe la casse
    df_eco.columns = [c.lower() for c in df_eco.columns]
    df_meteo.columns = [c.lower() for c in df_meteo.columns]

    # Mapping vers des noms standards
    map_cols = {
        'libelle_region': 'Région', 'region': 'Région', 'région': 'Région',
        'date': 'Date',
        'consommation': 'Consommation',
        'tmoy': 'Température', 'temperature': 'Température', 'température': 'Température'
    }
    df_eco = df_eco.rename(columns=map_cols)
    df_meteo = df_meteo.rename(columns=map_cols)

    # C. NETTOYAGE DES DATES (CRUCIAL POUR LA FUSION)
    # On force le format datetime et on retire l'heure/fuseau horaire (normalize)
    print("   -> Normalisation des dates...")
    df_eco['Date'] = pd.to_datetime(df_eco['Date'], utc=True).dt.tz_convert('Europe/Paris').dt.tz_localize(None).dt.normalize()
    df_meteo['Date'] = pd.to_datetime(df_meteo['Date'], utc=True).dt.tz_convert('Europe/Paris').dt.tz_localize(None).dt.normalize()

    # D. NETTOYAGE DES RÉGIONS (CRUCIAL POUR LA FUSION)
    # On retire les accents et on met en majuscule : "Île-de-France" devient "ILE-DE-FRANCE"
    print("   -> Normalisation des noms de régions...")
    df_eco['Région'] = df_eco['Région'].apply(normaliser_texte)
    df_meteo['Région'] = df_meteo['Région'].apply(normaliser_texte)

    # E. GESTION DES DOUBLONS
    df_eco = df_eco.groupby(['Région', 'Date'], as_index=False)['Consommation'].mean()
    df_meteo = df_meteo.groupby(['Région', 'Date'], as_index=False)['Température'].mean()

    # F. VERIFICATION AVANT FUSION
    # On regarde si on a des régions communes
    regions_eco = set(df_eco['Région'].unique())
    regions_meteo = set(df_meteo['Région'].unique())
    communes = regions_eco.intersection(regions_meteo)
    
    if len(communes) == 0:
        print("⚠️ ALERTE : Aucune région commune trouvée ! Vérifiez les noms :")
        print(f"Eco2Mix : {list(regions_eco)[:3]}")
        print(f"Météo   : {list(regions_meteo)[:3]}")
        return None

    # G. FUSION
    df_final = pd.merge(df_meteo, df_eco, on=['Région', 'Date'], how='inner')

    print("-" * 30)
    print(f"📊 RÉSULTAT FUSION : {len(df_final)} lignes")
    
    return df_final

# =========================================================================================
# MAIN
# =========================================================================================
if __name__ == "__main__":
    # 1. Vérif / Téléchargement Élec
    if not os.path.exists(FICHIER_ECO):
        telecharger_eco2mix()
    
    # 2. Vérif / Téléchargement Météo
    if not os.path.exists(FICHIER_METEO):
        telecharger_meteo()

    # 3. Fusion
    if os.path.exists(FICHIER_ECO) and os.path.exists(FICHIER_METEO):
        df_final = traiter_et_fusionner(FICHIER_ECO, FICHIER_METEO)
        
        if df_final is not None and not df_final.empty:
            df_final.to_csv(FICHIER_FINAL, index=False, sep=';')
            print(f"✅ SUCCÈS ! Fichier sauvegardé : {FICHIER_FINAL}")
            print(df_final.head())
        else:
            print("❌ La fusion a échoué (0 ligne).")