from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

OUT_PARQUET = PROCESSED / "panel_journalier.parquet"
OUT_CSV = PROCESSED / "panel_journalier.csv"


def get_latest_file(pattern: str) -> Path:
    files = sorted(RAW.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé pour {pattern}")
    return files[-1]


ECO = get_latest_file("eco2mix_regional_*.csv")
METEO = get_latest_file("temperature_regionale_*.csv")


# ----------------------------
# Helpers
# ----------------------------

def detect_sep(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        line = f.readline()
    return ";" if line.count(";") > line.count(",") else ","


def find_col_exact_then_contains(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """
    Cherche d'abord une correspondance exacte, puis une correspondance partielle.
    Exemple: si 'date' existe, on le prend avant 'date_heure'.
    """
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    # 1) exact match
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    # 2) contains match
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c

    return None


def compute_hdd(tmean: pd.Series, base: float = 15.0) -> pd.Series:
    return np.maximum(0.0, base - tmean)


def parse_numeric(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.str.replace(",", ".", regex=False)
    s = s.str.replace(r"[^0-9\.\-\+eE]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def normalize_region(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


# ----------------------------
# METEO
# ----------------------------

def load_meteo_daily(path: Path) -> pd.DataFrame:
    sep = detect_sep(path)
    df = pd.read_csv(path, sep=sep)

    date_col = find_col_exact_then_contains(df, ["date"])
    region_col = find_col_exact_then_contains(df, ["region", "libelle_region", "nom_region"])
    tmoy_col = find_col_exact_then_contains(df, ["tmoy", "t_moy", "temp_moy", "temperature_moy"])
    tmin_col = find_col_exact_then_contains(df, ["tmin"])
    tmax_col = find_col_exact_then_contains(df, ["tmax"])

    if not date_col or not region_col:
        raise ValueError(f"Météo: colonnes date/region introuvables. Colonnes: {list(df.columns)}")

    df["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.floor("D")
    df["region"] = normalize_region(df[region_col])

    if tmoy_col:
        df["tmean_c"] = parse_numeric(df[tmoy_col])
    else:
        if not tmin_col or not tmax_col:
            raise ValueError("Météo: pas de tmoy, et pas de tmin+tmax.")
        df["tmean_c"] = (parse_numeric(df[tmin_col]) + parse_numeric(df[tmax_col])) / 2.0

    out = df[["date", "region", "tmean_c"]].dropna()
    out = out.groupby(["date", "region"], as_index=False)["tmean_c"].mean()

    print(f"[preprocessing] météo: {len(out):,} lignes journalières")
    return out


# ----------------------------
# ECO2MIX
# ----------------------------

def load_eco_daily_chunks(path: Path, chunksize: int = 200_000) -> pd.DataFrame:
    sep = detect_sep(path)
    head = pd.read_csv(path, sep=sep, nrows=20)

    # IMPORTANT :
    # on veut 'date' exact si disponible, sinon fallback vers 'date_heure'
    date_col = find_col_exact_then_contains(head, ["date", "date_heure", "dateheure"])
    region_col = find_col_exact_then_contains(head, ["libelle_region", "region", "code_insee_region"])
    cons_col = find_col_exact_then_contains(head, ["consommation"])

    if not date_col or not region_col or not cons_col:
        raise ValueError(
            "eco2mix: colonnes non trouvées (date/region/consommation). "
            f"Colonnes: {list(head.columns)}"
        )

    print(f"[preprocessing] fichier eco2mix : {path}")
    print(f"[preprocessing] eco2mix sep='{sep}' date={date_col} region={region_col} cons={cons_col}")
    print(head[[date_col, region_col, cons_col]].head(5).to_string(index=False))

    usecols = [date_col, region_col, cons_col]

    dtype = {
        date_col: "string",
        region_col: "string",
        cons_col: "float32",
    }

    agg: Dict[Tuple[pd.Timestamp, str], Tuple[float, int]] = {}

    for i, chunk in enumerate(
        pd.read_csv(
            path,
            sep=sep,
            usecols=usecols,
            dtype=dtype,
            chunksize=chunksize,
        )
    ):
        # Cas 1: vraie colonne journalière
        if date_col == "date":
            dates = pd.to_datetime(chunk[date_col], format="%Y-%m-%d", errors="coerce")
        else:
            # Cas 2: fallback ISO datetime
            dates = pd.to_datetime(chunk[date_col], errors="coerce", utc=True).dt.tz_localize(None).dt.floor("D")

        regions = normalize_region(chunk[region_col])
        cons = chunk[cons_col]

        tmp = pd.DataFrame(
            {
                "date": dates,
                "region": regions,
                "cons": cons,
            }
        ).dropna(subset=["date", "region", "cons"])

        if tmp.empty:
            print(f"[preprocessing] eco2mix chunk {i+1}: 0 lignes utiles")
            continue

        g = tmp.groupby(["date", "region"], observed=True)["cons"].agg(["sum", "count"]).reset_index()

        for row in g.itertuples(index=False):
            key = (row.date, str(row.region))
            prev = agg.get(key)
            if prev is None:
                agg[key] = (float(row.sum), int(row.count))
            else:
                agg[key] = (prev[0] + float(row.sum), prev[1] + int(row.count))

        print(f"[preprocessing] eco2mix chunk {i+1}: {len(tmp):,} lignes utiles")

    if not agg:
        raise RuntimeError(
            "eco2mix: 0 lignes exploitables après parsing.\n"
            "Cause probable: mauvaise colonne date choisie ou format inattendu."
        )

    eco = pd.DataFrame(
        [
            {"date": d, "region": r, "consumption_mw": s / c}
            for (d, r), (s, c) in agg.items()
            if c > 0
        ]
    ).sort_values(["region", "date"]).reset_index(drop=True)

    print(f"[preprocessing] eco2mix: {len(eco):,} lignes journalières")
    return eco


# ----------------------------
# Pipeline
# ----------------------------

def main() -> None:
    print(f"[preprocessing] fichier eco2mix : {ECO}")
    print(f"[preprocessing] fichier meteo   : {METEO}")

    print("[preprocessing] Chargement eco2mix...")
    eco = load_eco_daily_chunks(ECO, chunksize=200_000)

    print("[preprocessing] Chargement météo...")
    meteo = load_meteo_daily(METEO)

    eco["date"] = pd.to_datetime(eco["date"], errors="coerce")
    meteo["date"] = pd.to_datetime(meteo["date"], errors="coerce")

    print("[preprocessing] Merge + HDD...")
    panel = eco.merge(meteo, on=["date", "region"], how="inner")

    if panel.empty:
        eco_regs = sorted(eco["region"].dropna().unique().tolist())[:10]
        met_regs = sorted(meteo["region"].dropna().unique().tolist())[:10]
        raise RuntimeError(
            "Merge vide (0 lignes). Probable mismatch des noms de régions.\n"
            f"Exemples eco2mix regions: {eco_regs}\n"
            f"Exemples meteo regions:  {met_regs}"
        )

    panel["hdd"] = compute_hdd(panel["tmean_c"])
    panel = panel.sort_values(["region", "date"]).reset_index(drop=True)

    panel.to_parquet(OUT_PARQUET, index=False)
    panel.to_csv(OUT_CSV, index=False)

    print(f"[preprocessing] OK -> {OUT_PARQUET}")
    print(f"[preprocessing] OK -> {OUT_CSV}")
    print(f"[preprocessing] lignes finales: {len(panel):,}")
    print(panel.head(5).to_string(index=False))


if __name__ == "__main__":
    main()