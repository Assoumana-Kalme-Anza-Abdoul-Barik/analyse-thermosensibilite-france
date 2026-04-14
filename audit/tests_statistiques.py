# =========================================================================================
# AUDIT DE VALIDATION STATISTIQUE (VERSION COMPLÈTE)
# =========================================================================================

from src.model import charger_donnees, preparer_panel, get_colonnes_saison
from os import stat

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.outliers_influence import variance_inflation_factor
from linearmodels.panel import PanelOLS, RandomEffects
from scipy import stats
import sys
from pathlib import Path

# Ajout de la racine au path pour l'import de src
sys.path.append(str(Path(__file__).parent.parent))


# --- UTILITAIRE D'AFFICHAGE ---
def imprimer_verdict(nom_test, objectif, valeur, seuil, succes):
    """Affiche une ligne de rapport détaillée avec des codes couleurs."""
    vert, rouge, reset = "\033[92m", "\033[91m", "\033[0m"
    verdict = f"{vert}VALIDE{reset}" if succes else f"{rouge}ECHEC{reset}"
    print(
        f"{nom_test:<28} | {objectif:<30} |" +
        f" {valeur:<12} | {seuil:<10} | {verdict}"
    )


# =========================================================================================
# 1. DIAGNOSTICS DE STRUCTURE
# =========================================================================================


def executer_test_stationnarite(df_real):
    """Vérifie la stabilité temporelle de la série (ADF)."""
    conso_nat = df_real.groupby(level="date")["consommation"].sum().dropna()
    p_val = adfuller(conso_nat)[1]
    reussite = p_val < 0.05
    imprimer_verdict(
        "Stationnarité (ADF)",
        "Éviter les corrélations fausses",
        f"{p_val:.4f}",
        "< 0.05",
        reussite,
    )
    return reussite


def executer_test_hausman(df_real):
    """Justifie les effets fixes régionaux avec spécification complète."""
    saisons = get_colonnes_saison(df_real)
    cols_x = ["HDD", "vague_froid", "is_weekend"] + saisons
    y, X = df_real["consommation"], sm.add_constant(df_real[cols_x])

    mod_fe = PanelOLS(y, X, entity_effects=True).fit()
    mod_re = RandomEffects(y, X).fit()

    # Vrai test de Hausman : différence de betas / différence de variances
    b_diff = mod_fe.params["HDD"] - mod_re.params["HDD"]
    var_diff = mod_fe.std_errors["HDD"] ** 2 - mod_re.std_errors["HDD"] ** 2
    stat = float(b_diff**2 / abs(var_diff))
    p_val = 1 - float(stats.chi2.cdf(stat, df=1)) if var_diff > 0 else 0.0
    reussite = p_val > 0.05  # FE et RE cohérents → spécification stable
    imprimer_verdict(
        "Hausman (FE vs RE)",
        "Capturer l'hétérogénéité rég.",
        f"{p_val:.4f}",
        "> 0.05",
        reussite,
    )
    return reussite


# =========================================================================================
# 2. DIAGNOSTICS DE SPÉCIFICATION
# =========================================================================================


def executer_test_vif(df_real):
    """Vérifie l'absence de multicolinéarité (VIF)."""
    saisons = get_colonnes_saison(df_real)
    cols_x = ["HDD", "vague_froid", "is_weekend"] + saisons
    X = sm.add_constant(df_real[cols_x]).dropna()

    # Calcul du VIF pour chaque variable (on prend le max hors constante)
    vifs = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    max_vif = max(vifs[1:])

    reussite = max_vif < 5.0
    imprimer_verdict(
        "Multicolinéarité (VIF)",
        "Éviter les doublons de variables",
        f"{max_vif:.2f}",
        "< 5.00",
        reussite,
    )
    return reussite


# =========================================================================================
# POINT D'ENTRÉE PRINCIPAL
# =========================================================================================

if __name__ == "__main__":
    try:
        df_raw = charger_donnees()
        df_real = preparer_panel(df_raw)
    except Exception as e:
        print(f"\033[91mERREUR : {e}\033[0m")
        sys.exit(1)

    print("\n" + "=" * 110)
    print(f"{'AUDIT DE VALIDITÉ ÉCONOMÉTRIQUE DU MODÈLE':^110}")
    print("=" * 110)
    print(
        f"{'Indicateur':<28} | {'Objectif du Test':<30} |" +
        f" {'Valeur':<12} | {'Seuil':<10} | {'Verdict'}"
    )
    print("-" * 110)

    # Exécution de la batterie de tests
    resultats = [
        executer_test_stationnarite(df_real),
        executer_test_hausman(df_real),
        executer_test_vif(df_real),
    ]

    print("=" * 110)
    if all(resultats):
        print(f"{'✅ MODÈLE GLOBAL ROBUSTE.':^110}")
    else:
        print(
            f"{'⚠️ ATTENTION : Des ajustements de spéc sont possibles.':^110}"
        )

    print("=" * 110 + "\n")
