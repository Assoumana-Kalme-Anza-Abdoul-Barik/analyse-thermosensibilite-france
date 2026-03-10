"""
Téléchargement et préparation des données :
- Eco2mix (consommation électrique régionale)
- Météo-France (températures TN/TX)
- Enrichissement géographique (stations → régions)
- Fusion et agrégation mensuelle
"""

import os
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point


DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# Eco2mix
# ==========================================================

class Eco2mixDownloader:
    """Télécharge et prétraite les données Eco2mix régionales."""

    URL = (
        "https://odre.opendatasoft.com/api/explore/v2.1/"
        "catalog/datasets/eco2mix-regional-cons-def/"
        "exports/csv?lang=fr&timezone=Europe%2FParis"
        "&use_labels=true&delimiter=%3B"
    )
    COLS_UTILES = ["Date", "Région", "Consommation (MW)"]

    def __init__(self, start_date: str = "2008-01-01",
                 end_date: str = "2025-12-31") -> None:
        self.start_date = start_date
        self.end_date = end_date

    def download(self) -> Path:
        """Télécharge le CSV Eco2mix et le sauvegarde brut localement."""
        print("Téléchargement des données Eco2mix...")
        dest_raw = DATA_DIR / "eco2mix_raw.csv"
        with requests.get(self.URL, stream=True) as response:
            response.raise_for_status()
            with open(dest_raw, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
        size_mb = dest_raw.stat().st_size / 1024 / 1024
        print(f"Téléchargement terminé ({size_mb:.1f} Mo).")
        return dest_raw

    def filter(self, raw_path: Path) -> pd.DataFrame:
        """Lit le CSV par chunks, filtre la période et les colonnes utiles."""
        chunks = []
        for chunk in pd.read_csv(raw_path, sep=";", low_memory=False,
                                 chunksize=100_000):
            if "Date" not in chunk.columns:
                raise ValueError(
                    "La colonne 'Date' n'existe pas dans le fichier."
                )
            chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce")
            chunk = chunk[
                (chunk["Date"] >= self.start_date) &
                (chunk["Date"] <= self.end_date)
            ]
            cols = [c for c in self.COLS_UTILES if c in chunk.columns]
            chunks.append(chunk[cols])
        return pd.concat(chunks, ignore_index=True)

    def run(self) -> Path:
        """Exécute le pipeline complet et sauvegarde le fichier réduit."""
        raw_path = self.download()
        df = self.filter(raw_path)
        raw_path.unlink()  # supprime le fichier brut une fois filtré
        dest = DATA_DIR / "eco2mix_reduit.csv"
        df.to_csv(dest, index=False, sep=";")
        size_mb = dest.stat().st_size / 1024 / 1024
        print(f"Fichier sauvegardé : {dest} ({size_mb:.2f} Mo)")
        return dest


# ==========================================================
# Météo-France
# ==========================================================

class MeteoDownloader:
    """Télécharge et prétraite les données de température Météo-France."""

    URLS = [
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/SH_TN_metropole.zip",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/SH_TX_metropole.zip",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/SH_TN_Outremer.zip",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/SH_TX_Outremer.zip",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/Liste_SH_TN_metro.csv",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/Liste_SH_TX_metro.csv",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/Liste_SH_TN_OM.csv",
        "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/"
        "REF_CC/LSH/Liste_SH_TX_OM.csv",
    ]

    def __init__(self, start_year: int = 2008, end_year: int = 2025) -> None:
        self.start_year = start_year
        self.end_year = end_year

    def _download_file(self, url: str) -> Path:
        """Télécharge un fichier si absent, retourne son chemin local."""
        filepath = DATA_DIR / url.split("/")[-1]
        if filepath.exists():
            print(f"{filepath.name} existe déjà → skip")
            return filepath
        print(f"Téléchargement de {filepath.name}...")
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        filepath.write_bytes(response.content)
        return filepath

    def _unzip(self, path: Path) -> None:
        """Décompresse un fichier ZIP dans DATA_DIR."""
        if path.suffix != ".zip":
            return
        print(f"Décompression : {path.name}")
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(DATA_DIR)

    def download_all(self) -> None:
        """Télécharge et décompresse tous les fichiers météo."""
        for url in self.URLS:
            path = self._download_file(url)
            self._unzip(path)
        print("Tous les fichiers météo sont téléchargés.")

    def _import_temperature(self, stations: pd.DataFrame,
                            type_temp: str) -> pd.DataFrame:
        """Importe les valeurs TN ou TX pour un ensemble de stations."""
        if type_temp == "TN":
            cols = {
                "fichier": "nom_fichier_n",
                "usuel": "nom_usuel_n",
                "lat": "latitude(°)_n",
                "lon": "longitude(°)_n",
                "valeur": "temp_TN"
            }
        elif type_temp == "TX":
            cols = {
                "fichier": "nom_fichier_x",
                "usuel": "nom_usuel_x",
                "lat": "latitude(°)_x",
                "lon": "longitude(°)_x",
                "valeur": "temp_TX"
            }
        else:
            raise ValueError("type_temp doit être 'TN' ou 'TX'")

        all_data = []
        for _, station in stations.iterrows():
            chemin = DATA_DIR / station[cols["fichier"]]
            if not chemin.exists():
                continue
            df = pd.read_csv(chemin, sep=";", comment="#", skiprows=2,
                             on_bad_lines="skip")
            if "VALEUR" not in df.columns:
                continue
            df = df.rename(columns={"VALEUR": cols["valeur"]})
            df["station"] = station["num_poste"]
            df["nom_usuel"] = station[cols["usuel"]]
            df["lat"] = station[cols["lat"]]
            df["lon"] = station[cols["lon"]]
            all_data.append(df)

        if all_data:
            return pd.concat(all_data, ignore_index=True)
        return pd.DataFrame()

    def run(self) -> Path:
        """Exécute le pipeline complet météo et sauvegarde le fichier final."""
        self.download_all()

        stations_n = pd.read_csv(DATA_DIR / "Liste_SH_TN_metro.csv",
                                 sep=";", skiprows=2)
        stations_x = pd.read_csv(DATA_DIR / "Liste_SH_TX_metro.csv",
                                 sep=";", skiprows=2)
        stations = pd.merge(stations_n, stations_x, on="num_poste",
                            suffixes=("_n", "_x"))

        print("Import TN...")
        df_tn = self._import_temperature(stations, "TN")
        print("Import TX...")
        df_tx = self._import_temperature(stations, "TX")

        df = pd.merge(
            df_tn, df_tx,
            on=["station", "nom_usuel", "lat", "lon", "YYYYMM"],
            how="outer"
        )
        df["temp_moy"] = (df["temp_TN"] + df["temp_TX"]) / 2
        df["YYYYMM"] = df["YYYYMM"].astype(str)
        df["année"] = df["YYYYMM"].str[:4].astype(int)
        df = df[(df["année"] >= self.start_year) &
                (df["année"] <= self.end_year)]
        df = df.dropna(subset=["temp_moy"])

        dest = DATA_DIR / "temperatures_2008_2025.csv"
        df.to_csv(dest, sep=";", index=False)
        print(f"Fichier sauvegardé : {dest} | Shape : {df.shape}")
        return dest


# ==========================================================
# Enrichissement géographique
# ==========================================================

class GeoEnricher:
    """Associe chaque station météo à sa région administrative."""

    REGIONS_URL = (
        "https://raw.githubusercontent.com/gregoiredavid/"
        "france-geojson/master/regions-avec-outre-mer.geojson"
    )

    def run(self, meteo_path: Path) -> Path:
        """Enrichit le fichier météo avec les régions et sauvegarde."""
        print("Chargement du fichier météo...")
        df = pd.read_csv(meteo_path, sep=";")

        stations = df[["station", "nom_usuel", "lat", "lon"]].drop_duplicates()
        stations["geometry"] = stations.apply(
            lambda r: Point(r["lon"], r["lat"]), axis=1
        )
        stations_gdf = gpd.GeoDataFrame(
            stations, geometry="geometry", crs="EPSG:4326"
        )

        print("Chargement des régions...")
        regions = gpd.read_file(self.REGIONS_URL).to_crs(epsg=4326)

        print("Association stations → régions...")
        joined = gpd.sjoin(stations_gdf, regions, how="left",
                           predicate="within")
        mapping = (
            joined[["station", "nom", "code"]]
            .drop_duplicates()
            .rename(columns={"nom": "Region", "code": "Code"})
        )

        df_final = df.merge(mapping, on="station", how="left")

        moy_region = df_final.groupby("Region")["temp_moy"].mean()
        df_final["temp_moy_region"] = df_final["Region"].map(moy_region)

        dest = DATA_DIR / "temperatures_2008_2025_FINAL.csv"
        df_final.to_csv(dest, sep=";", index=False)
        print(f"Fichier sauvegardé : {dest}")
        return dest


# ==========================================================
# Fusion
# ==========================================================

class DataFusion:
    """Agrège Eco2mix en mensuel et fusionne avec les températures."""

    def _aggregate_eco2mix(self) -> pd.DataFrame:
        """Agrège la consommation journalière en moyenne mensuelle."""
        df = pd.read_csv(DATA_DIR / "eco2mix_reduit.csv", sep=";")
        df = df.dropna(subset=["Consommation (MW)", "Région"])
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df["YYYYMM"] = df["Date"].dt.strftime("%Y%m")

        df_mensuel = (
            df.groupby(["Région", "YYYYMM"], as_index=False)[
                "Consommation (MW)"
            ]
            .mean()
            .rename(columns={
                "Consommation (MW)": "Conso_moy_mensuelle",
                "Région": "Region"
            })
        )

        dest = DATA_DIR / "eco2mix_mensuel.csv"
        df_mensuel.to_csv(dest, sep=";", index=False)
        print(f"Eco2mix mensuel sauvegardé : {dest}")
        return df_mensuel

    def run(self) -> Path:
        """Fusionne température et consommation, sauvegarde dataset final."""
        df_conso = self._aggregate_eco2mix()

        df_temp = pd.read_csv(
            DATA_DIR / "temperatures_2008_2025_FINAL.csv",
            sep=";"
        )

        for df in (df_temp, df_conso):
            df["YYYYMM"] = df["YYYYMM"].astype(str)
            df["Region"] = df["Region"].astype(str)

        df_final = pd.merge(
            df_temp, df_conso,
            on=["Region", "YYYYMM"],
            how="inner"
        )

        dest = DATA_DIR / "DATASET_FINAL_PROJET.csv"
        df_final.to_csv(dest, sep=";", index=False)
        print(f"Dataset final sauvegardé : {dest} | Shape : {df_final.shape}")
        return dest


# ==========================================================
# Pipeline global
# ==========================================================

if __name__ == "__main__":
    Eco2mixDownloader().run()
    meteo_path = MeteoDownloader().run()
    final_meteo_path = GeoEnricher().run(meteo_path)
    DataFusion().run()
