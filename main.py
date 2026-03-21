import sys
sys.stdout.reconfigure(encoding='utf-8')

from pathlib import Path
from src.preprocessing import preprocess
from src.model import fit_all_periodes, fit_par_annee
from src.visualization import (
    plot_scatter_temp_conso,
    plot_beta_par_annee,
    plot_carte_regionale,
    plot_hiver_vs_ete
)

COORDS_REGIONS = {
    "Ile-de-France": (48.85, 2.35),
    "Auvergne-Rhone-Alpes": (45.75, 4.85),
    "Bretagne": (48.11, -1.67),
    "Hauts-de-France": (50.63, 3.06),
    "Nouvelle-Aquitaine": (44.84, -0.58),
    "Occitanie": (43.60, 1.44),
    "Grand Est": (48.57, 7.75),
    "Normandie": (49.18, -0.36),
    "Pays de la Loire": (47.47, -0.55),
    "Bourgogne-Franche-Comte": (47.28, 5.00),
    "Centre-Val de Loire": (47.75, 1.67),
    "Provence-Alpes-Cote d'Azur": (43.93, 6.07),
}

if __name__ == "__main__":

    print("==> Chargement et preprocessing...")
    df = preprocess()
    df = df.dropna(subset=["consommation", "temperature", "HDD"])

    print("==> Analyse exploratoire...")
    plot_scatter_temp_conso(df)
    plot_hiver_vs_ete(df)

    print("==> Modelisation...")
    results_periodes = fit_all_periodes(df)
    Path("data").mkdir(exist_ok=True)
    results_periodes.to_csv("data/resultats_periodes.csv", index=False)
    print(results_periodes)

    print("==> Visualisations...")
    plot_beta_par_annee(results_periodes)
    plot_carte_regionale(results_periodes, COORDS_REGIONS)

    print("==> Bonus modeles annuels...")
    results_annees = fit_par_annee(df)
    results_annees.to_csv("data/resultats_annees.csv", index=False)

    print("==> Pipeline termine.")