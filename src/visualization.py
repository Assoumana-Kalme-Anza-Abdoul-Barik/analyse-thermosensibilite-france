import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

OUTPUT_DIR = Path("public/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# GRAPH 1 - Temperature vs Consommation
# =========================================================
def plot_scatter_temp_conso(df: pd.DataFrame, region: str = None) -> None:
    """Nuage de points Temperature / Consommation avec tendance."""

    sub = df[df["HDD"] > 0].copy()

    if region:
        sub = sub[sub["region"] == region]

    fig, ax = plt.subplots(figsize=(10, 6))

    scatter = ax.scatter(
        sub["temperature"],
        sub["consommation"],
        c=sub["annee"],
        cmap="viridis",
        alpha=0.4,
        s=10
    )

    plt.colorbar(scatter, ax=ax, label="Annee")
    ax.set_xlabel("Temperature (C)")
    ax.set_ylabel("Consommation (MW)")
    ax.set_title(f"Temperature vs Consommation - {region or 'France entiere'}")

    z = np.polyfit(sub["temperature"], sub["consommation"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(sub["temperature"].min(), sub["temperature"].max(), 200)
    ax.plot(x_line, p(x_line), "r--", linewidth=2,
            label=f"Tendance: {z[0]:.0f} MW/C")

    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "scatter_temp_conso.png", dpi=150)
    plt.close()
    print("OK Graphique 1 sauvegarde")


# =========================================================
# GRAPH 2 - Evolution beta par periode
# =========================================================
def plot_beta_par_annee(results_df: pd.DataFrame) -> None:
    """Evolution de la thermosensibilite par periode."""

    agg = results_df.groupby("periode")["beta"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(agg["periode"], agg["beta"], color="steelblue", edgecolor="white")
    ax.set_xlabel("Periode")
    ax.set_ylabel("beta moyen (MW par degre perdu)")
    ax.set_title("Evolution de la thermosensibilite electrique francaise")

    for i, row in agg.iterrows():
        ax.text(i, row["beta"], f"{row['beta']:.0f}", ha="center", va="bottom")

    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "beta_par_periode.png", dpi=150)
    plt.close()
    print("OK Graphique 2 sauvegarde")


# =========================================================
# GRAPH 3 - Carte regionale
# =========================================================
def plot_carte_regionale(results_df: pd.DataFrame, coords: dict) -> None:
    """Carte simple (scatter geo) des beta regionaux."""

    agg = results_df.groupby("region")["beta"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 10))
    norm = mcolors.Normalize(vmin=agg["beta"].min(), vmax=agg["beta"].max())
    cmap = plt.cm.RdYlBu_r

    for _, row in agg.iterrows():
        if row["region"] not in coords:
            continue
        lat, lon = coords[row["region"]]
        color = cmap(norm(row["beta"]))
        ax.scatter(lon, lat, color=color, s=300, zorder=5)
        ax.annotate(
            f"{row['region']}\n{row['beta']:.0f} MW/C",
            (lon, lat),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="MW supplementaires par degre perdu")
    ax.set_title("Thermosensibilite electrique par region")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "carte_regionale.png", dpi=150)
    plt.close()
    print("OK Graphique 3 sauvegarde")


# =========================================================
# GRAPH 4 - Saisonnalite
# =========================================================
def plot_hiver_vs_ete(df: pd.DataFrame) -> None:
    """Consommation moyenne par mois."""

    agg = df.groupby("mois")["consommation"].mean().reset_index()
    mois_labels = ["Jan", "Fev", "Mar", "Avr", "Mai", "Jun",
                   "Jul", "Aou", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(agg["mois"], agg["consommation"], color="coral", edgecolor="white")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(mois_labels)
    ax.set_xlabel("Mois")
    ax.set_ylabel("Consommation moyenne (MW)")
    ax.set_title("Saisonnalite de la consommation electrique")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "saisonnalite.png", dpi=150)
    plt.close()
    print("OK Graphique 4 sauvegarde")