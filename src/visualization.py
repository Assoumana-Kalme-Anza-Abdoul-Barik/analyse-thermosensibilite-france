from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

PROCESSED = Path("data/processed")
FIGURES = Path("reports/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

PANEL_PARQUET = PROCESSED / "panel_journalier.parquet"
PANEL_CSV = PROCESSED / "panel_journalier.csv"


def load_panel() -> pd.DataFrame:
    if PANEL_PARQUET.exists():
        df = pd.read_parquet(PANEL_PARQUET)
    elif PANEL_CSV.exists():
        df = pd.read_csv(PANEL_CSV)
    else:
        raise FileNotFoundError("Aucun panel trouvé dans data/processed/")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date", "region", "consumption_mw", "hdd", "tmean_c"])


def plot_temp_vs_consumption(panel: pd.DataFrame) -> Path:
    plt.figure()
    plt.scatter(panel["tmean_c"], panel["consumption_mw"], s=4)
    plt.xlabel("Température moyenne (°C)")
    plt.ylabel("Consommation moyenne journalière (MW)")
    plt.title("Température vs consommation")
    out = FIGURES / "scatter_temperature_consommation.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def plot_beta_by_year(panel: pd.DataFrame) -> Path:
    df = panel.copy()
    df["year"] = df["date"].dt.year

    rows = []
    for year, g in df.groupby("year"):
        if len(g) < 30:
            continue
        X = sm.add_constant(g["hdd"])
        model = sm.OLS(g["consumption_mw"], X, missing="drop").fit()
        rows.append({
            "year": year,
            "beta": float(model.params.get("hdd", float("nan")))
        })

    beta_df = pd.DataFrame(rows).sort_values("year")
    beta_df.to_csv(FIGURES / "beta_par_annee.csv", index=False)

    plt.figure()
    plt.plot(beta_df["year"], beta_df["beta"], marker="o")
    plt.xlabel("Année")
    plt.ylabel("Beta (MW/°C)")
    plt.title("Thermosensibilité par année")
    out = FIGURES / "beta_par_annee.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def plot_one_region(panel: pd.DataFrame, region: str) -> Path:
    df = panel[panel["region"] == region].copy()

    plt.figure()
    plt.scatter(df["tmean_c"], df["consumption_mw"], s=5)
    plt.xlabel("Température moyenne (°C)")
    plt.ylabel("Consommation moyenne journalière (MW)")
    plt.title(f"Température vs consommation - {region}")
    out = FIGURES / f"scatter_{region.lower().replace(' ', '_').replace('-', '_')}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def main() -> None:
    panel = load_panel()

    print(f"[viz] Panel chargé : {len(panel):,} lignes")

    f1 = plot_temp_vs_consumption(panel)
    f2 = plot_beta_by_year(panel)

    # exemple sur une région
    region_example = sorted(panel["region"].unique())[0]
    f3 = plot_one_region(panel, region_example)

    print(f"[viz] OK -> {f1}")
    print(f"[viz] OK -> {f2}")
    print(f"[viz] OK -> {f3}")


if __name__ == "__main__":
    main()