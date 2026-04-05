import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import seaborn as sns
import plotly.express as px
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
def plot_beta_par_periode(results_df: pd.DataFrame) -> None:
    """Evolution de la thermosensibilite par periode.
    
    Attend : df issu de estimer_beta_par_periode()
             colonnes : 'periode', 'beta_HDD', 'ci_low', 'ci_high'
    """
    # Tri chronologique des périodes
    agg = results_df[["periode", "beta_HDD", "ci_low", "ci_high"]].copy()
    agg = agg.sort_values("periode").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    
    bars = ax.bar(agg["periode"], agg["beta_HDD"], color="steelblue", edgecolor="white")
    
    # Barres d'erreur (IC 95%)
    yerr_low  = agg["beta_HDD"] - agg["ci_low"]
    yerr_high = agg["ci_high"]  - agg["beta_HDD"]
    ax.errorbar(
        agg["periode"], agg["beta_HDD"],
        yerr=[yerr_low, yerr_high],
        fmt="none", color="black", capsize=5, linewidth=1.5
    )

    ax.set_xlabel("Periode")
    ax.set_ylabel("beta_HDD moyen (MW par degre perdu)")
    ax.set_title("Evolution de la thermosensibilite electrique francaise")

    for i, row in agg.iterrows():
        ax.text(i, row["beta_HDD"] + yerr_high.iloc[i] + 5,
                f"{row['beta_HDD']:.0f}", ha="center", va="bottom", fontsize=9)

    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "beta_par_periode.png", dpi=150)
    plt.close()
    print("OK Graphique 2 sauvegarde")


# =========================================================
# GRAPH 3 - Carte regionale
# =========================================================
def plot_carte_regionale(results_df: pd.DataFrame, coords: dict = None) -> None:
    """Carte simple (scatter geo) des beta regionaux.
    
    Attend : df issu de estimer_beta_par_region()
             colonnes : 'region', 'beta_HDD'
    """
    if coords is None:
        coords = {
            "Auvergne-Rhône-Alpes":        (45.7640,  4.8357),
            "Bourgogne-Franche-Comté":     (47.2805,  4.9994),
            "Bretagne":                    (48.2020, -2.9326),
            "Centre-Val de Loire":         (47.7516,  1.6751),
            "Grand Est":                   (48.6998,  6.1878),
            "Hauts-de-France":             (50.4801,  2.7937),
            "Île-de-France":               (48.8499,  2.6370),
            "Normandie":                   (49.1829,  0.3707),
            "Nouvelle-Aquitaine":          (45.7087,  0.6269),
            "Occitanie":                   (43.8927,  3.2828),
            "Pays de la Loire":            (47.7633, -0.3299),
            "Provence-Alpes-Côte d'Azur": (43.9352,  6.0679),
        }

    # Utilise beta_HDD au lieu de beta
    agg = results_df[["region", "beta_HDD"]].dropna().copy()

    fig, ax = plt.subplots(figsize=(8, 10))
    norm = mcolors.Normalize(vmin=agg["beta_HDD"].min(), vmax=agg["beta_HDD"].max())
    cmap = plt.cm.RdYlBu_r

    for _, row in agg.iterrows():
        if row["region"] not in coords:
            continue
        lat, lon = coords[row["region"]]
        color = cmap(norm(row["beta_HDD"]))
        ax.scatter(lon, lat, color=color, s=300, zorder=5)
        ax.annotate(
            f"{row['region']}\n{row['beta_HDD']:.0f} MW/C",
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


def generer_carte_thermosensibilite_de_model(
    df_beta_region: pd.DataFrame,
    output_dir: Path | None = None
) -> pd.DataFrame:
    """Génère la carte interactive et statique de thermosensibilité à partir de df_beta_region.
    
    UNIQUE FONCTION POUR LA CARTE - Utilise SEULEMENT la sortie de src.model.run_thermosensibilite()
    
    Parameters
    ----------
    df_beta_region : pd.DataFrame
        DataFrame issu de run_thermosensibilite()[\"beta_region\"]
        Colonnes attendues : 'region', 'beta_HDD'
    output_dir : Path | None
        Répertoire de sortie (défaut: public/figures)
    
    Returns
    -------
    pd.DataFrame
        DataFrame enrichi avec région et beta_HDD
    
    Example
    -------
    >>> from src.model import run_thermosensibilite
    >>> from src.visualization import generer_carte_thermosensibilite_de_model
    >>> resultats = run_thermosensibilite(df_raw)
    >>> generer_carte_thermosensibilite_de_model(resultats[\"beta_region\"])
    """
    
    if output_dir is None:
        output_dir = OUTPUT_DIR
    
    print("🗺️ CARTE DES THERMOSENSIBILITÉS RÉGIONALES")
    print("=" * 50)
    
    # Préparer les données
    df = df_beta_region[['region', 'beta_HDD']].dropna().copy()
    df = df.sort_values('beta_HDD', ascending=True).reset_index(drop=True)
    
    # Afficher statistiques
    if len(df) > 0:
        print(f"\n📊 Coefficient moyen HDD: {df['beta_HDD'].mean():.2f} MW/°C")
        print(f"🏠 Coefficients régionaux:")
        for _, row in df.iterrows():
            print(f"   {row['region']}: {row['beta_HDD']:+.2f} MW/°C")
    
    # Créer la carte interactive avec Plotly
    fig = px.bar(
        df,
        x='beta_HDD',
        y='region',
        orientation='h',
        color='beta_HDD',
        color_continuous_scale='RdYlBu_r',
        title='Thermosensibilité Électrique par Région Française',
        labels={'beta_HDD': 'β HDD (MW/°C)', 'region': 'Région'},
        hover_data=['region', 'beta_HDD']
    )
    
    fig.update_layout(
        title_x=0.5,
        xaxis_title='β HDD (MW par degré perdu)',
        yaxis_title='Région',
        coloraxis_colorbar_title='β HDD',
        height=600
    )
    
    html_path = output_dir / 'thermosensibilite_regions.html'
    fig.write_html(html_path)
    print(f"\n✅ Carte interactive sauvegardée: {html_path}")
    
    # Créer la visualisation statique avec matplotlib
    if len(df) > 0:
        plt.figure(figsize=(12, 8))
        norm_vals = (df['beta_HDD'] - df['beta_HDD'].min()) / (df['beta_HDD'].max() - df['beta_HDD'].min())
        colors = plt.cm.RdYlBu_r(norm_vals)
        
        bars = plt.barh(df['region'], df['beta_HDD'], color=colors, edgecolor='black', linewidth=0.5)
        
        plt.title('Thermosensibilité Électrique par Région Française', fontsize=14, pad=15)
        plt.xlabel('β HDD (MW/°C)', fontsize=12)
        plt.ylabel('Région', fontsize=12)
        plt.grid(axis='x', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, df['beta_HDD']):
            plt.text(value + 2, bar.get_y() + bar.get_height() / 2, f'{value:.1f}',
                    ha='left', va='center', fontsize=9)
        
        output_png = output_dir / 'thermosensibilite_regions_bar.png'
        plt.tight_layout()
        plt.savefig(output_png, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✅ Graphique en barres sauvegardé: {output_png}")
    
    # Résumé
    if len(df) > 0:
        print("\n📍 RÉGIONS LES PLUS THERMOSENSIBLES:")
        top_regions = df.nlargest(3, 'beta_HDD')
        for _, row in top_regions.iterrows():
            print(f"   {row['region']}: {row['beta_HDD']:.2f} MW/°C")
        
        print("\n📍 RÉGIONS MOINS THERMOSENSIBLES:")
        bottom_regions = df.nsmallest(3, 'beta_HDD')
        for _, row in bottom_regions.iterrows():
            print(f"   {row['region']}: {row['beta_HDD']:.2f} MW/°C")
    
    return df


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


# =========================================================
# GRAPH 5 - Histogrammes (Temperature et HDD)
# =========================================================
def plot_histogrammes(df: pd.DataFrame) -> None:
    """Histogrammes des temperatures et HDD."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(df['temperature'], bins=30, kde=True, color='skyblue', ax=axes[0])
    axes[0].set_title("Histogramme des temperatures")
    axes[0].set_xlabel("Temperature (°C)")

    sns.histplot(df['HDD'], bins=30, kde=True, color='salmon', ax=axes[1])
    axes[1].set_title("Histogramme des HDD")
    axes[1].set_xlabel("HDD (°C)")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "histogrammes.png", dpi=150)
    plt.close()
    print("OK Graphique 5 sauvegarde")


# =========================================================
# GRAPH 6 - Nuages de points (Temperature vs Conso / HDD vs Conso)
# =========================================================
def plot_nuages_points(df: pd.DataFrame) -> None:
    """Nuages de points Temperature vs Conso et HDD vs Conso."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(df['temperature'], df['consommation'], alpha=0.3, s=5)
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Consommation (MW)")
    axes[0].set_title("Temperature vs Consommation")
    axes[0].grid(alpha=0.3)

    axes[1].scatter(df['HDD'], df['consommation'], alpha=0.3, s=5, color='red')
    axes[1].set_xlabel("HDD (°C)")
    axes[1].set_ylabel("Consommation (MW)")
    axes[1].set_title("HDD vs Consommation")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "nuages_points.png", dpi=150)
    plt.close()
    print("OK Graphique 6 sauvegarde")


# =========================================================
# GRAPH 7 - Boxplots par region
# =========================================================
def plot_boxplots_regions(df: pd.DataFrame) -> None:
    """Distribution de la consommation par region."""

    plt.figure(figsize=(14, 6))
    sns.boxplot(x='region', y='consommation', data=df)
    plt.xticks(rotation=45)
    plt.title("Distribution de la consommation par region")
    plt.ylabel("Consommation (MW)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "boxplots_regions.png", dpi=150)
    plt.close()
    print("OK Graphique 7 sauvegarde")


# =========================================================
# GRAPH 8 - Vagues de froid
# =========================================================
def plot_vagues_froid(df: pd.DataFrame) -> None:
    """Consommation moyenne pendant les vagues de froid."""

    vagues_froid = df[df['vague_froid'] == True].copy() if 'vague_froid' in df.columns \
                   else df[df['temperature'] < 5].copy()

    if len(vagues_froid) == 0:
        print("Aucune vague de froid detectee")
        return

    vagues_froid['type_jour'] = vagues_froid['jour_semaine'].apply(
        lambda x: 'week-end' if x >= 5 else 'semaine'
    )

    cons_par_type = vagues_froid.groupby('type_jour')['consommation'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x='type_jour', y='consommation', data=cons_par_type,
                palette='coolwarm', ax=ax)
    ax.set_title("Consommation moyenne pendant les vagues de froid")
    ax.set_ylabel("Consommation (MW)")
    ax.set_xlabel("Type de jour")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "vagues_froid.png", dpi=150)
    plt.close()
    print("OK Graphique 8 sauvegarde")


# =========================================================
# GRAPH 9 - Matrice de correlation
# =========================================================
def plot_matrice_correlation(df: pd.DataFrame) -> None:
    """Matrice de correlation entre consommation, energie et temperature."""

    cols_corr  = ['consommation', 'nucleaire', 'solaire', 'temperature', 'HDD']
    cols_dispo = [col for col in cols_corr if col in df.columns]

    corr_matrix = df[cols_dispo].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Matrice de correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "matrice_correlation.png", dpi=150)
    plt.close()
    print("OK Graphique 9 sauvegarde")


# =========================================================
# GRAPH 10 - Heatmap beta croise (region x periode)  ← NOUVEAU
# =========================================================
def plot_heatmap_beta_croise(df_pivot: pd.DataFrame) -> None:
    """Heatmap de la matrice beta_HDD région × période.
    
    Attend : df issu de estimer_beta_croise() → df_pivot
             index=region, colonnes=periodes + 'Δ% 2016→2024'
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        df_pivot,
        annot=True, fmt=".1f",
        cmap="RdYlBu_r",
        linewidths=0.5,
        ax=ax
    )
    ax.set_title("Matrice beta_HDD — Region x Periode (MW/°C·jour)")
    ax.set_xlabel("Periode")
    ax.set_ylabel("Region")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "heatmap_beta_croise.png", dpi=150)
    plt.close()
    print("OK Graphique 10 sauvegarde")


# =========================================================
# Fonction principale
# =========================================================
def plot_all_exploratory(df: pd.DataFrame) -> None:
    """Genere tous les graphiques d'analyse exploratoire."""
    print("\n--- Generation des graphiques exploratoires ---")
    plot_histogrammes(df)
    plot_nuages_points(df)
    plot_boxplots_regions(df)
    plot_vagues_froid(df)
    plot_matrice_correlation(df)
    print("--- Graphiques exploratoires termines ---\n")


def plot_all_modelisation(
    df: pd.DataFrame,
    df_beta_periode: pd.DataFrame,
    df_beta_region: pd.DataFrame,
    df_beta_croise_pivot: pd.DataFrame,
    region: str = None,
) -> None:
    """Genere tous les graphiques issus de la modelisation.
    
    Parameters
    ----------
    df                  : dataset enrichi (issu de preprocess)
    df_beta_periode     : issu de estimer_beta_par_periode()
    df_beta_region      : issu de estimer_beta_par_region()
    df_beta_croise_pivot: issu de estimer_beta_croise() [pivot]
    region              : optionnel, filtre le scatter sur une région
    """
    print("\n--- Generation des graphiques de modelisation ---")
    plot_scatter_temp_conso(df, region=region)
    plot_beta_par_periode(df_beta_periode)
    generer_carte_thermosensibilite_de_model(df_beta_region)
    plot_heatmap_beta_croise(df_beta_croise_pivot)
    print("--- Graphiques de modelisation termines ---\n")
