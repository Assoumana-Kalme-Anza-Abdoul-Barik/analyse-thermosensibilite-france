import pandas as pd
import urllib.parse
from src.config import FICHIER_ECO, FICHIER_METEO, COLONNES_API_ECO

# =========================================================================================
# 1. TÉLÉCHARGEMENT ÉLECTRICITÉ (DYNAMIQUE)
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
        # On ne filtre plus manuellement ici, on utilise la liste de la config
        url = f"{API_URL}?lang=fr&timezone=Europe%2FParis&delimiter=%3B&refine=libelle_region:{region_encoded}"
        try:
            # Utilisation dynamique de la liste de config
            df = pd.read_csv(url, sep=';', usecols=COLONNES_API_ECO)
            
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
        
        # On groupe par Région/Date et on fait la moyenne de TOUTES les colonnes numériques (Nucléaire, Solaire, etc.)
        df_quotidien = df_final.groupby(['libelle_region', 'date']).mean(numeric_only=True).reset_index()
        
        # On sauvegarde avec les noms techniques (le renommage se fera dans preprocessing)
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
        
        # On sauvegarde tel quel
        df.to_csv(FICHIER_METEO, index=False, sep=';')
        return df
    except Exception as e:
        print(f"❌ Erreur météo : {e}")
        return None