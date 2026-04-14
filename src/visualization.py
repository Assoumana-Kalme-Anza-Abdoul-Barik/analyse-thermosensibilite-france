"""
visualisation.py
================
Génération des figures pour l'analyse de thermosensibilité électrique.

Figures exploratoires
---------------------
    1. plot_histogrammes          — Distributions température & HDD
    2. plot_saisonnalite          — Saisonnalité consommation + HDD
    3. plot_conso_temp_nationale  — Consommation totale & température nationale
    4. plot_scatter_3annees       — Scatter 3 années clés avec droites de rég.

Figures de modélisation
-----------------------
    5. plot_beta_par_periode            — β HDD par sous-période avec IC 95 %
    6. plot_heatmap_beta_croise         — Heatmap β HDD région × période + Δ%
    7. plot_variation_thermosensibilite — Variation % 2016→2024 par région
    8. plot_carte_choroplethe           — Carte choroplèthe β HDD (geopandas)
    9. plot_beta_annuel                 — β HDD annuel avec IC 95 % + tendance
    10. plot_residus_modele             — Diagnostics des résidus (3 panneaux)

Usage
-----
    from visualisation import plot_all_exploratory, plot_all_modelisation

    plot_all_exploratory(df)
    plot_all_modelisation(df, df_beta_periode, df_beta_region,
    df_beta_croise_pivot)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = Path("public/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    }
)

# Palettes
COLORS_PERIODES: list[str] = ["#1a3d6b", "#3266ad", "#aac8ef"]
PERIODES: list[str] = ["2016-2019", "2020-2021", "2022-2024"]
ANNEES_CLES: list[int] = [2016, 2020, 2024]
COLORS_ANNEES: list[str] = ["#1a3d6b", "#3266ad", "#e8a838"]
CONSO_COLOR: str = "#2C6BAC"
TEMP_COLOR: str = "#C0392B"
HDD_COLOR: str = "#E67E22"

MOIS_LABELS: list[str] = [
    "Jan",
    "Fév",
    "Mar",
    "Avr",
    "Mai",
    "Jun",
    "Jul",
    "Aoû",
    "Sep",
    "Oct",
    "Nov",
    "Déc",
]

# Correspondance noms RTE (majuscules) → noms GeoJSON (accentués)
_MAP_NOMS_REGIONS: dict[str, str] = {
    "Auvergne-Rhône-Alpes": "Auvergne-Rhône-Alpes",
    "Bourgogne-Franche-Comté": "Bourgogne-Franche-Comté",
    "Bretagne": "Bretagne",
    "Centre-Val de Loire": "Centre-Val de Loire",
    "Grand Est": "Grand Est",
    "Hauts-de-France": "Hauts-de-France",
    "Île-de-France": "Île-de-France",
    "Normandie": "Normandie",
    "Nouvelle-Aquitaine": "Nouvelle-Aquitaine",
    "Occitanie": "Occitanie",
    "Pays de la Loire": "Pays de la Loire",
    "Provence-Alpes-Côte d'Azur": "Provence-Alpes-Côte d'Azur",
    # Variantes majuscules issues du dataset RTE
    "AUVERGNE-RHONE-ALPES": "Auvergne-Rhône-Alpes",
    "BOURGOGNE-FRANCHE-COMTE": "Bourgogne-Franche-Comté",
    "BRETAGNE": "Bretagne",
    "CENTRE-VAL DE LOIRE": "Centre-Val de Loire",
    "GRAND EST": "Grand Est",
    "HAUTS-DE-FRANCE": "Hauts-de-France",
    "ILE-DE-FRANCE": "Île-de-France",
    "NORMANDIE": "Normandie",
    "NOUVELLE-AQUITAINE": "Nouvelle-Aquitaine",
    "OCCITANIE": "Occitanie",
    "PAYS DE LA LOIRE": "Pays de la Loire",
    "PROVENCE-ALPES-COTE D'AZUR": "Provence-Alpes-Côte d'Azur",
    "PROVENCE-ALPES-COTE D AZUR": "Provence-Alpes-Côte d'Azur",
}


# =============================================================================
# UTILITAIRES PRIVÉS
# =============================================================================


def _save(name: str) -> None:
    """Sauvegarde la figure courante dans OUTPUT_DIR et la ferme."""
    plt.savefig(OUTPUT_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  OK  {name}")


def _col_date(df: pd.DataFrame) -> str:
    """Retourne le nom de la colonne date (insensible à la casse)."""
    for col in df.columns:
        if col.lower() == "date":
            return col
    raise KeyError("Colonne 'date' introuvable dans le DataFrame.")


def _ensure_is_hiver(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la colonne 'is_hiver' si absente (1 = déc/jan/fév, 0 sinon)."""
    if "is_hiver" not in df.columns:
        df = df.copy()
        df["is_hiver"] = df["mois"].isin([12, 1, 2]).astype(int)
    return df


# =============================================================================
# FIGURE 1 — Distributions température & HDD
# =============================================================================


def plot_histogrammes(df: pd.DataFrame) -> None:
    """
    Distributions des températures journalières et des HDD.

    Apports :
    - Seuil HDD = 15 °C tracé sur l'histogramme des températures.
    - Annotation de la proportion d'observations à HDD = 0 (jours sans
      besoin de chauffage), fait statistique clé pour justifier la
      construction de la variable HDD via la fonction max(0, 15 − T).
    """
    pct_hdd_zero = (df["HDD"] == 0).mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Distributions des variables thermiques",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # — Température
    sns.histplot(
        df["temperature"],
        bins=35,
        kde=True,
        color="#5a8fd4",
        edgecolor="white",
        alpha=0.85,
        ax=axes[0],
    )
    axes[0].axvline(
        15,
        color=HDD_COLOR,
        linewidth=1.8,
        linestyle="--",
        label="Seuil HDD = 15 °C",
    )
    axes[0].set_title("Distribution des températures journalières")
    axes[0].set_xlabel("Température (°C)")
    axes[0].set_ylabel("Fréquence")
    axes[0].legend(frameon=False)

    # — HDD
    sns.histplot(
        df["HDD"],
        bins=35,
        kde=True,
        color="#e07b6a",
        edgecolor="white",
        alpha=0.85,
        ax=axes[1],
    )
    axes[1].set_title("Distribution des Heating Degree Days (HDD)")
    axes[1].set_xlabel("HDD (°C·jour)")
    axes[1].set_ylabel("Fréquence")

    ymax = axes[1].get_ylim()[1]
    axes[1].annotate(
        f"{pct_hdd_zero:.1f} % des observations\n"
        "ont HDD = 0\n(jours ≥ 15 °C)",
        xy=(0, ymax * 0.90),
        xytext=(4, ymax * 0.72),
        arrowprops=dict(arrowstyle="->", color="#333", lw=1.2),
        fontsize=9.5,
        color="#333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3e0", alpha=0.9),
    )

    plt.tight_layout()
    _save("histogrammes.png")


# =============================================================================
# FIGURE 2 — Saisonnalité consommation + HDD (double axe)
# =============================================================================


def plot_saisonnalite(df: pd.DataFrame) -> None:
    """
    Consommation électrique moyenne et HDD moyen par mois sur double axe.

    Apport : la courbe HDD moyen sur axe secondaire permet de visualiser
    directement la co-évolution entre besoin de chauffage et consommation
    électrique mois par mois, justifiant l'usage du HDD comme régresseur.
    """
    agg = (
        df.groupby("mois")
        .agg(
            consommation=("consommation", "mean"),
            hdd_moyen=("HDD", "mean"),
        )
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax2 = ax1.twinx()

    ax1.bar(
        agg["mois"],
        agg["consommation"],
        color=CONSO_COLOR,
        alpha=0.75,
        width=0.6,
        label="Consommation moyenne (MW)",
    )
    ax2.plot(
        agg["mois"],
        agg["hdd_moyen"],
        color=HDD_COLOR,
        linewidth=2.2,
        marker="o",
        markersize=6,
        label="HDD moyen (°C·jour)",
    )
    ax2.fill_between(
        agg["mois"], agg["hdd_moyen"], alpha=0.12, color=HDD_COLOR
    )

    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(MOIS_LABELS)
    ax1.set_xlabel("Mois")
    ax1.set_ylabel("Consommation moyenne (MW)", color=CONSO_COLOR)
    ax2.set_ylabel("HDD moyen (°C·jour)", color=HDD_COLOR)
    ax1.tick_params(axis="y", labelcolor=CONSO_COLOR)
    ax2.tick_params(axis="y", labelcolor=HDD_COLOR)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax1.set_title(
        "Saisonnalité de la consommation électrique et des HDD",
        fontsize=13,
        fontweight="bold",
    )

    handles = [
        Patch(
            facecolor=CONSO_COLOR,
            alpha=0.75,
            label="Consommation moyenne (MW)",
        ),
        Line2D(
            [0],
            [0],
            color=HDD_COLOR,
            linewidth=2.2,
            marker="o",
            markersize=6,
            label="HDD moyen (°C·jour)",
        ),
    ]
    ax1.legend(handles=handles, loc="upper right", frameon=False)
    plt.tight_layout()
    _save("saisonnalite.png")


# =============================================================================
# FIGURE 3 — Consommation totale & température nationale
# =============================================================================


def plot_conso_temp_nationale(df: pd.DataFrame) -> None:
    """
    Consommation totale agrégée vs température moyenne nationale (2016–2024).
    Double axe permettant de visualiser la relation inverse et la saisonnalité
    sur l'ensemble de la période d'étude.
    """
    col_date = _col_date(df)
    df_plot = df.copy()
    df_plot["Date_dt"] = pd.to_datetime(df_plot[col_date])

    df_nat = (
        df_plot.groupby(pd.Grouper(key="Date_dt", freq="ME"))
        .agg(
            consommation=("consommation", "sum"),
            temperature=("temperature", "mean"),
        )
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()

    ax1.fill_between(
        df_nat["Date_dt"],
        df_nat["consommation"],
        alpha=0.15,
        color=CONSO_COLOR,
    )
    ax1.plot(
        df_nat["Date_dt"],
        df_nat["consommation"],
        color=CONSO_COLOR,
        linewidth=2,
    )
    ax2.fill_between(
        df_nat["Date_dt"], df_nat["temperature"], alpha=0.10, color=TEMP_COLOR
    )
    ax2.plot(
        df_nat["Date_dt"],
        df_nat["temperature"],
        color=TEMP_COLOR,
        linewidth=2,
        linestyle="--",
    )
    ax2.axhline(0, color=TEMP_COLOR, linewidth=0.8, linestyle=":", alpha=0.5)

    ax1.set_title(
        "Consommation totale & température moyenne nationale (2016–2024)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax1.set_ylabel("Consommation totale (MW)", color=CONSO_COLOR)
    ax2.set_ylabel("Température moyenne (°C)", color=TEMP_COLOR)
    ax1.tick_params(axis="y", labelcolor=CONSO_COLOR)
    ax2.tick_params(axis="y", labelcolor=TEMP_COLOR)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    handles = [
        Line2D(
            [0],
            [0],
            color=CONSO_COLOR,
            linewidth=2,
            label="Consommation totale (MW)",
        ),
        Line2D(
            [0],
            [0],
            color=TEMP_COLOR,
            linewidth=2,
            linestyle="--",
            label="Température moyenne (°C)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.05),
    )
    plt.tight_layout()
    _save("conso_temp_nationale.png")


# =============================================================================
# FIGURE 4 — Scatter 3 années clés avec droites de régression
# =============================================================================


def plot_scatter_3annees(df: pd.DataFrame, region: str | None = None) -> None:
    """
    Nuage de points température vs consommation pour les années 2016, 2020
    et 2024, avec une droite de régression OLS
    et son équation pour chaque année.

    Restreint aux jours froids (T < 15 °C) pour isoler le signal de chauffage.
    Permet de visualiser le glissement temporel de la thermosensibilité
    avant même la modélisation formelle.

    Parameters
    ----------
    df     : Dataset enrichi.
    region : Filtre optionnel sur une région administrative.
    """
    col_date = _col_date(df)
    df_plot = df.copy()
    df_plot["Date_dt"] = pd.to_datetime(df_plot[col_date])
    df_plot["annee"] = df_plot["Date_dt"].dt.year

    sub = df_plot[df_plot["temperature"] < 15]
    if region:
        sub = sub[sub["region"] == region]

    fig, ax = plt.subplots(figsize=(11, 7))

    for annee, color in zip(ANNEES_CLES, COLORS_ANNEES):
        data = sub[sub["annee"] == annee]
        if len(data) < 10:
            warnings.warn(
                f"Moins de 10 observations pour l'année {annee} — ignorée."
            )
            continue

        ax.scatter(
            data["temperature"],
            data["consommation"],
            color=color,
            alpha=0.25,
            s=14,
            zorder=2,
        )

        slope, intercept, r_value, *_ = stats.linregress(
            data["temperature"], data["consommation"]
        )
        x_line = np.linspace(
            data["temperature"].min(), data["temperature"].max(), 200
        )
        ax.plot(
            x_line,
            intercept + slope * x_line,
            color=color,
            linewidth=2.2,
            zorder=3,
            label=f"{annee}  —  {slope:.0f} MW/°C  (R²={r_value**2:.2f})",
        )

    ax.axvline(
        15,
        color="grey",
        linewidth=1.2,
        linestyle=":",
        alpha=0.7,
        label="Seuil chauffage (15 °C)",
    )

    titre = (
        f"Relation température–consommation : 2016/2020/2024 — {region}"
        if region
        else "Relation température–consommation : évolution 2016 /"
        " 2020 / 2024\n (jours froids uniquement, T < 15 °C)"
    )
    ax.set_title(titre, fontsize=13, fontweight="bold")
    ax.set_xlabel("Température moyenne journalière (°C)")
    ax.set_ylabel("Consommation électrique (MW)")
    ax.legend(frameon=False, fontsize=10)
    plt.tight_layout()

    suffix = f"_{region.replace(' ', '_')}" if region else ""
    _save(f"scatter_3annees{suffix}.png")


# =============================================================================
# FIGURE 5 — β HDD par sous-période avec IC 95 %
# =============================================================================


def plot_beta_par_periode(results_df: pd.DataFrame) -> None:
    """
    Évolution du coefficient β HDD entre les trois sous-périodes.
    Les barres d'erreur représentent les intervalles de confiance à 95 %.

    Parameters
    ----------
    results_df : Issu de estimer_beta_par_periode().
            Colonnes attendues : 'periode', 'beta_HDD', 'ci_low', 'ci_high'.
    """
    agg = (
        results_df[["periode", "beta_HDD", "ci_low", "ci_high"]]
        .copy()
        .sort_values("periode")
        .reset_index(drop=True)
    )

    yerr_low = agg["beta_HDD"] - agg["ci_low"]
    yerr_high = agg["ci_high"] - agg["beta_HDD"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        agg["periode"],
        agg["beta_HDD"],
        color=COLORS_PERIODES[: len(agg)],
        width=0.45,
        edgecolor="white",
        zorder=3,
    )
    ax.errorbar(
        agg["periode"],
        agg["beta_HDD"],
        yerr=[yerr_low, yerr_high],
        fmt="none",
        color="#333",
        capsize=6,
        linewidth=1.5,
        zorder=4,
    )

    for i, row in agg.iterrows():
        ax.text(
            i,
            row["beta_HDD"] + yerr_high.iloc[i] + 1.5,
            f"{row['beta_HDD']:.1f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    ax.set_ylim(bottom=agg["ci_low"].min() - 10)
    ax.set_xlabel("Période")
    ax.set_ylabel("β HDD (MW/°C·jour)")
    ax.set_title(
        "Évolution de la thermosensibilité électrique française par période",
        fontsize=13,
        fontweight="bold",
    )
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g MW"))
    plt.tight_layout()
    _save("beta_par_periode.png")


# =============================================================================
# FIGURE 6 — Heatmap β HDD région × période + Δ%
# =============================================================================


def plot_heatmap_beta_croise(df_pivot: pd.DataFrame) -> None:
    """
    Heatmap de la matrice β HDD région × période.
    La colonne Δ% 2016→2024 est affichée avec une palette divergente distincte
    pour séparer visuellement les niveaux absolus des variations relatives.

    Parameters
    ----------
    df_pivot : Issu de estimer_beta_croise() — format pivot.
               Index = régions, colonnes = périodes + 'Δ% 2016→2024'.
    """
    cols_periode = [c for c in PERIODES if c in df_pivot.columns]
    delta_col = "Δ% 2016→2024"
    has_delta = delta_col in df_pivot.columns

    cols_display = cols_periode + ([delta_col] if has_delta else [])
    widths = [3] * len(cols_periode) + ([2] if has_delta else [])
    n_cols = len(cols_display)

    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(3 * len(cols_periode) + (2 if has_delta else 0) + 1, 8),
        gridspec_kw={"width_ratios": widths},
    )
    if n_cols == 1:
        axes = [axes]

    beta_data = df_pivot[cols_periode]
    vmin, vmax = beta_data.values.min(), beta_data.values.max()

    for i, col in enumerate(cols_periode):
        sns.heatmap(
            df_pivot[[col]],
            annot=True,
            fmt=".0f",
            cmap="YlOrRd",
            vmin=vmin,
            vmax=vmax,
            linewidths=0.5,
            linecolor="white",
            cbar=(i == len(cols_periode) - 1),
            cbar_kws={"label": "β HDD (MW/°C·jour)", "shrink": 0.6},
            ax=axes[i],
        )
        axes[i].set_title(col, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Région" if i == 0 else "")
        if i > 0:
            axes[i].set_yticklabels([])

    if has_delta:
        delta_data = df_pivot[[delta_col]]
        dlim = max(
            abs(float(delta_data.values.min())),
            abs(float(delta_data.values.max())),
        )
        sns.heatmap(
            delta_data,
            annot=True,
            fmt=".1f",
            cmap="RdBu",
            vmin=-dlim,
            vmax=dlim,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "Δ% (2016→2024)", "shrink": 0.6},
            ax=axes[-1],
        )
        axes[-1].set_title("Δ% 2016→2024", fontsize=10, fontweight="bold")
        axes[-1].set_xlabel("")
        axes[-1].set_yticklabels([])

    fig.suptitle(
        "Matrice β HDD — Région × Période (MW/°C·jour)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    _save("heatmap_beta_croise.png")


# =============================================================================
# FIGURE 7 — Variation de thermosensibilité 2016 → 2024 par région
# =============================================================================


def plot_variation_thermosensibilite(df_pivot: pd.DataFrame) -> None:
    """
    Barres horizontales représentant la variation relative (Δ%) du β HDD
    entre la première et la dernière sous-période, par région.
    Code couleur : baisse faible (gris) / modérée (orange) / forte (rouge).

    Parameters
    ----------
    df_pivot : Issu de estimer_beta_croise() — format pivot.
        Index = régions, colonnes = périodes + optionnellement 'Δ% 2016→2024'.
    """
    p0, p1 = PERIODES[0], PERIODES[-1]
    df_delta = df_pivot.copy()
    delta_col = "Δ% 2016→2024"

    if delta_col not in df_delta.columns:
        if p0 not in df_delta.columns or p1 not in df_delta.columns:
            warnings.warn(
                "Colonnes de périodes manquantes — graphique ignoré."
            )
            return
        df_delta[delta_col] = (
            (df_delta[p1] - df_delta[p0]) / df_delta[p0] * 100
        ).round(1)

    df_delta = df_delta[[delta_col]].sort_values(delta_col)

    def _color(val: float) -> str:
        if val < -8:
            return "#c0392b"
        if val < -4:
            return "#e67e22"
        return "#888888"

    colors = [_color(v) for v in df_delta[delta_col]]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(
        df_delta.index,
        df_delta[delta_col],
        color=colors,
        height=0.6,
        zorder=3,
    )

    for bar, val in zip(bars, df_delta[delta_col]):
        ax.text(
            val - 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} %",
            ha="right",
            va="center",
            fontsize=9,
        )

    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_title(
        "Variation de thermosensibilité 2016 → 2024 par région",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Variation relative du β HDD (%)")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g %%"))

    legend_els = [
        Patch(facecolor="#c0392b", label="Baisse forte (> −8 %)"),
        Patch(facecolor="#e67e22", label="Baisse modérée (−4 % à −8 %)"),
        Patch(facecolor="#888888", label="Baisse faible (< −4 %)"),
    ]
    ax.legend(handles=legend_els, loc="upper left", frameon=False, fontsize=9)
    plt.tight_layout()
    _save("variation_thermosensibilite.png")


# =============================================================================
# FIGURE 8 — Carte choroplèthe β HDD par région (geopandas)
# =============================================================================


def plot_carte_choroplethe(df_beta_region: pd.DataFrame) -> None:
    """
    Carte choroplèthe des coefficients β HDD régionaux via geopandas.
    Télécharge automatiquement le GeoJSON simplifié des régions françaises.

    Parameters
    ----------
    df_beta_region : Issu de estimer_beta_par_region().
                     Colonnes attendues : 'region', 'beta_HDD'.

    Notes
    -----
    Nécessite : pip install geopandas
    """
    try:
        import geopandas as gpd
    except ImportError:
        warnings.warn(
            "geopandas non installé (pip install geopandas). "
            "Graphique carte ignoré."
        )
        return

    geojson_url = (
        "https://raw.githubusercontent.com/gregoiredavid/france-geojson/"
        "master/regions-version-simplifiee.geojson"
    )
    try:
        gdf = gpd.read_file(geojson_url)
    except Exception as exc:
        warnings.warn(f"Impossible de charger le GeoJSON : {exc}")
        return

    beta_df = df_beta_region[["region", "beta_HDD"]].copy()
    beta_df["region_norm"] = (
        beta_df["region"].map(_MAP_NOMS_REGIONS).fillna(beta_df["region"])
    )
    gdf = gdf.merge(beta_df, left_on="nom", right_on="region_norm", how="left")

    fig, ax = plt.subplots(figsize=(10, 10))
    gdf.plot(
        column="beta_HDD",
        cmap="YlOrRd",
        linewidth=0.6,
        edgecolor="white",
        legend=True,
        legend_kwds={
            "label": "β HDD (MW/°C·jour)",
            "orientation": "horizontal",
            "shrink": 0.6,
            "pad": 0.02,
        },
        missing_kwds={"color": "#eeeeee", "label": "Données manquantes"},
        ax=ax,
    )

    for _, row in gdf.iterrows():
        if pd.notna(row.get("beta_HDD")):
            centroid = row.geometry.centroid
            ax.annotate(
                f"{row['beta_HDD']:.0f}",
                xy=(centroid.x, centroid.y),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#222",
            )

    ax.set_title(
        "Thermosensibilité électrique régionale — β HDD moyen (2016–2024)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.axis("off")
    plt.tight_layout()
    _save("carte_choroplethe.png")


# =============================================================================
# FIGURE 9 — β HDD estimé année par année avec IC 95 %
# =============================================================================


def plot_beta_annuel(df: pd.DataFrame) -> None:
    """
    Estime le β HDD par OLS simple (correction HC3) pour chaque année
    et représente l'évolution avec intervalles de confiance à 95 %
    et droite de tendance linéaire.

    Offre une granularité temporelle supérieure aux trois sous-périodes,
    permettant d'identifier des ruptures ponctuelles
    (ex. crise énergétique 2022).

    Parameters
    ----------
    df : Dataset enrichi.
    """
    col_date = _col_date(df)
    df_plot = _ensure_is_hiver(df.copy())
    df_plot["Date_dt"] = pd.to_datetime(df_plot[col_date])
    df_plot["annee"] = df_plot["Date_dt"].dt.year

    rows: list[dict] = []
    for annee, group in df_plot.groupby("annee"):
        g_clean = group.dropna(subset=["consommation", "HDD", "is_hiver"])
        if len(g_clean) < 50:
            continue
        X = sm.add_constant(g_clean[["HDD", "is_hiver"]])
        res = sm.OLS(g_clean["consommation"], X, missing="drop").fit(
            cov_type="HC3"
        )
        ci = res.conf_int().loc["HDD"]
        rows.append(
            {
                "annee": annee,
                "beta_HDD": res.params["HDD"],
                "ci_low": ci[0],
                "ci_high": ci[1],
            }
        )

    if not rows:
        warnings.warn("Aucune données suffisante pour plot_beta_annuel.")
        return

    df_ann = pd.DataFrame(rows).sort_values("annee")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(
        df_ann["annee"],
        df_ann["ci_low"],
        df_ann["ci_high"],
        alpha=0.18,
        color=CONSO_COLOR,
        label="IC 95 %",
    )
    ax.plot(
        df_ann["annee"],
        df_ann["beta_HDD"],
        color=CONSO_COLOR,
        linewidth=2.2,
        marker="o",
        markersize=7,
        label="β HDD estimé (MW/°C·jour)",
    )

    z = np.polyfit(df_ann["annee"], df_ann["beta_HDD"], 1)
    x_line = np.linspace(df_ann["annee"].min(), df_ann["annee"].max(), 100)
    ax.plot(
        x_line,
        np.polyval(z, x_line),
        color=TEMP_COLOR,
        linewidth=1.5,
        linestyle="--",
        label=f"Tendance : {z[0]:.2f} MW/an",
    )

    ax.set_xticks(df_ann["annee"])
    ax.set_xlabel("Année")
    ax.set_ylabel("β HDD (MW/°C·jour)")
    ax.set_title(
        "Évolution annuelle de la thermosensibilité électrique (2016–2024)\n"
        "avec intervalles de confiance à 95 %",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    _save("beta_annuel.png")


# =============================================================================
# FIGURE 10 — Diagnostics des résidus du modèle global
# =============================================================================


def plot_residus_modele(df: pd.DataFrame) -> None:
    """
    Diagnostics visuels des résidus du modèle PanelOLS global
    en trois panneaux :
      (a) Résidus vs valeurs ajustées — détection d'hétéroscédasticité.
      (b) Résidus dans le temps      — détection de structure résiduelle.
      (c) QQ-plot des résidus        — vérification de la normalité.


    Parameters
    ----------
    df : Dataset enrichi.
    """
    col_date = _col_date(df)
    df_panel = _ensure_is_hiver(df.copy())
    df_panel["Date_dt"] = pd.to_datetime(df_panel[col_date])

    for col in ("is_weekend", "vague_froid"):
        if col in df_panel.columns:
            df_panel[col] = df_panel[col].astype(int)
        else:
            warnings.warn(
                f"Colonne '{col}' absente — exclue du modèle résidus."
            )

    regressors = ["HDD", "is_hiver"] + [
        c for c in ("is_weekend", "vague_froid") if c in df_panel.columns
    ]
    df_panel = (
        df_panel.set_index(["region", "Date_dt"])
        .sort_index()
        .dropna(subset=["consommation"] + regressors)
    )

    y = df_panel["consommation"]
    X = df_panel[regressors]
    res = PanelOLS(y, X, entity_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )

    fitted = res.fitted_values.values.flatten()
    resid = res.resids.values.flatten()
    dates = df_panel.index.get_level_values("Date_dt")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Diagnostics des résidus — Modèle PanelOLS global",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    # (a) Résidus vs valeurs ajustées
    axes[0].scatter(fitted, resid, alpha=0.08, s=6, color="#3266ad")
    axes[0].axhline(0, color=TEMP_COLOR, linewidth=1.5, linestyle="--")
    axes[0].set_xlabel("Valeurs ajustées (MW)")
    axes[0].set_ylabel("Résidus (MW)")
    axes[0].set_title("(a) Résidus vs valeurs ajustées")

    # (b) Résidus dans le temps
    axes[1].scatter(dates, resid, alpha=0.05, s=4, color="#3266ad")
    axes[1].axhline(0, color=TEMP_COLOR, linewidth=1.5, linestyle="--")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Résidus (MW)")
    axes[1].set_title("(b) Résidus dans le temps")
    axes[1].tick_params(axis="x", labelrotation=30)

    # (c) QQ-plot
    sm.qqplot(
        resid, line="s", ax=axes[2], alpha=0.3, markersize=2, color="#3266ad"
    )
    axes[2].set_title("(c) QQ-plot des résidus")
    axes[2].set_xlabel("Quantiles théoriques")
    axes[2].set_ylabel("Quantiles observés")

    plt.tight_layout()
    _save("residus_modele.png")


# =============================================================================
# ORCHESTRATION
# =============================================================================


def plot_all_exploratory(df: pd.DataFrame) -> None:
    """
    Génère les 4 figures exploratoires.

    Parameters
    ----------
    df : Dataset enrichi issu du prétraitement.
    """
    print("\n--- Graphiques exploratoires ---")
    plot_histogrammes(df)
    plot_saisonnalite(df)
    plot_conso_temp_nationale(df)
    plot_scatter_3annees(df)
    print("--- Fin graphiques exploratoires ---\n")


def plot_all_modelisation(
    df: pd.DataFrame,
    df_beta_periode: pd.DataFrame,
    df_beta_region: pd.DataFrame,
    df_beta_croise_pivot: pd.DataFrame,
) -> None:
    """
    Génère les 6 figures de modélisation et validation économétrique.

    Parameters
    ----------
    df                   : Dataset enrichi issu du prétraitement.
    df_beta_periode      : Issu de estimer_beta_par_periode().
                           Colonnes : 'periode','beta_HDD','ci_low','ci_high'.
    df_beta_region       : Issu de estimer_beta_par_region().
                           Colonnes : 'region', 'beta_HDD'.
    df_beta_croise_pivot : Issu de estimer_beta_croise() — format pivot.
                           Index = régions, colonnes= périodes +'Δ% 2016→2024'.
    """
    print("\n--- Graphiques de modélisation ---")
    plot_beta_par_periode(df_beta_periode)
    plot_heatmap_beta_croise(df_beta_croise_pivot)
    plot_variation_thermosensibilite(df_beta_croise_pivot)
    plot_carte_choroplethe(df_beta_region)
    plot_beta_annuel(df)
    plot_residus_modele(df)
    print("--- Fin graphiques de modélisation ---\n")
