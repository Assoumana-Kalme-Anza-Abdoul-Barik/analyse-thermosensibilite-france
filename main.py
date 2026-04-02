import sys
sys.stdout.reconfigure(encoding='utf-8')

from pathlib import Path
from src.preprocessing import preprocess
from src.model import (
    charger_donnees,
    preparer_panel,
    get_colonnes_saison,
    run_thermosensibilite,
)
from src.visualization import (
    plot_scatter_temp_conso,
    plot_beta_par_periode,
    plot_carte_regionale,
    plot_hiver_vs_ete,
    plot_heatmap_beta_croise,
    plot_all_exploratory,
    plot_all_modelisation,
)

if __name__ == "__main__":

    # ─────────────────────────────────────────────
    # 1. PREPROCESSING
    # ─────────────────────────────────────────────
    print("==> Chargement et preprocessing...")
    df = preprocess()
    df = df.dropna(subset=["consommation", "temperature", "HDD"])

    # ─────────────────────────────────────────────
    # 2. ANALYSE EXPLORATOIRE
    # ─────────────────────────────────────────────
    print("==> Analyse exploratoire...")
    plot_scatter_temp_conso(df)
    plot_hiver_vs_ete(df)
    plot_all_exploratory(df)

    # ─────────────────────────────────────────────
    # 3. MODÉLISATION
    # ─────────────────────────────────────────────
    print("==> Modelisation...")
    resultats = run_thermosensibilite(df)

    df_panel              = resultats["panel"]
    df_beta_periode       = resultats["beta_periode"]
    df_beta_region        = resultats["beta_region"]
    df_beta_croise_detail = resultats["beta_croise_detail"]
    df_beta_croise_pivot  = resultats["beta_croise_pivot"]

    # ─────────────────────────────────────────────
    # 4. SAUVEGARDE DES RÉSULTATS
    # ─────────────────────────────────────────────
    print("==> Sauvegarde des resultats...")
    Path("data").mkdir(exist_ok=True)
    df_beta_periode.to_csv("data/resultats_beta_periode.csv",       index=False)
    df_beta_region.to_csv("data/resultats_beta_region.csv",         index=False)
    df_beta_croise_detail.to_csv("data/resultats_beta_croise.csv",  index=False)
    df_beta_croise_pivot.to_csv("data/resultats_beta_pivot.csv")

    print(df_beta_periode)
    print(df_beta_region)
    print(df_beta_croise_pivot)

    # ─────────────────────────────────────────────
    # 5. VISUALISATIONS MODÉLISATION
    # ─────────────────────────────────────────────
    print("==> Visualisations...")
    plot_all_modelisation(
        df                   = df,
        df_beta_periode      = df_beta_periode,
        df_beta_region       = df_beta_region,
        df_beta_croise_pivot = df_beta_croise_pivot,
    )

    print("==> Pipeline termine.")