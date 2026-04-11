"""
Estimation de la thermosensibilité électrique par région française.

Ce module exécute une modélisation économétrique à plusieurs niveaux pour
évaluer l'impact de la température (HDD) sur la consommation d'électricité.

Pipeline d'analyse :
    1. Chargement      : Importation du dataset final (journalier).
    2. Structuration   : Données au format Panel (Région × Date).

    3. Modèle global   : PanelOLS avec effets fixes régionaux.
                         └─ Spécification : HDD, saisons, is_weekend,
                            vague_froid.

    4. β par période   : PanelOLS avec effets fixes régionaux sur
                         sous-périodes.
                         └─ Spécification réduite : HDD, saisons.

    5. β par région    : OLS simple par entité (série temporelle, 1D).
                         └─ Spécification réduite : HDD, saisons.

    6. β croisé        : OLS simple (Région × Période) pour la
                         matrice d'évolution.
                         └─ Spécification réduite : HDD, saisons.

Note : Les variables 'is_weekend' et 'vague_froid' sont exclues des
modèles locaux (étapes 4, 5, 6) pour garantir la robustesse
statistique (prévention de la colinéarité parfaite due à une
variance nulle sur des petits sous-échantillons).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

from src.config import FICHIER_FINAL

# =========================================================================================
# CONSTANTES
# =========================================================================================

MIN_OBS: int = 50

PERIODES: Dict[str, Tuple[str, str]] = {
    "2016-2019": ("2016-01-01", "2019-12-31"),
    "2020-2021": ("2020-01-01", "2021-12-31"),
    "2022-2024": ("2022-01-01", "2024-12-31"),
}

# =========================================================================================
# CHARGEMENT
# =========================================================================================


def charger_donnees(path: str | Path = FICHIER_FINAL) -> pd.DataFrame:
    """
    Charge le dataset final depuis le CSV.

    Parameters
    ----------
    path : Chemin vers le fichier (défaut : src.config.FICHIER_FINAL).

    Returns
    -------
    DataFrame brut chargé.
    """
    print(f"[data] Chargement : {Path(path).name}")
    # Adapte le séparateur selon le format réel de ton fichier issu de
    # preprocess.py
    df = pd.read_csv(path, sep=";")
    print(f"[data] {len(df):,} lignes | {df['region'].nunique()} régions")
    return df

# =========================================================================================
# 1. PRÉPARATION DU PANEL
# =========================================================================================


def preparer_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prépare le DataFrame brut au format panel (région, date).

    Transformations :
    - Conversion de la date en datetime
    - Encodage is_weekend et vague_froid en int (0/1)
    - Encodage des saisons via get_dummies
    - Indexation MultiIndex (région, date)

    Parameters
    ----------
    df : DataFrame brut issu de charger_donnees().

    Returns
    -------
    df_panel : DataFrame indexé (région, date), trié.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Conversion bool vers int
    for col in ("is_weekend", "vague_froid"):
        if col in df.columns:
            df[col] = df[col].astype(int)
        else:
            warnings.warn(f"Colonne '{col}' absente du DataFrame.")

    # PAR CELUI-CI :
    if "saison" in df.columns:
        # On crée une seule variable binaire : 1 si Hiver, 0 sinon
        df["is_hiver"] = (df["saison"] == "Hiver").astype(int)

        return df.set_index(["region", "date"]).sort_index()


def get_colonnes_saison(df_panel: pd.DataFrame) -> List[str]:
    """Retourne les colonnes de dummies saison présentes dans le panel."""
    return ["is_hiver"] if "is_hiver" in df_panel.columns else []


def filtrer_periode(df_panel: pd.DataFrame, start: str,
                    end: str) -> pd.DataFrame:
    """Filtre le panel sur un intervalle de dates [start, end]."""
    dates = df_panel.index.get_level_values("date")
    return df_panel[(dates >= start) & (dates <= end)]

# =========================================================================================
# 2. MODÈLE GLOBAL — PanelOLS effets fixes région
# =========================================================================================


def estimer_modele_global(df_panel: pd.DataFrame,
                          saison_cols: List[str]) -> None:
    """
    Estime le modèle PanelOLS global sur l'ensemble du panel.
    """
    colonnes_X = ["HDD", "vague_froid", "is_weekend"] + saison_cols
    y = df_panel["consommation"]
    X = df_panel[colonnes_X]

    resultats = PanelOLS(
        y, X, entity_effects=True, time_effects=False
    ).fit(cov_type="clustered", cluster_entity=True)

    print(resultats.summary)

    beta = resultats.params["HDD"]
    se = resultats.std_errors["HDD"]
    ci = resultats.conf_int().loc["HDD"]
    print(f"\n→ β HDD      : {beta:.2f} MW/°C·jour")
    print(f"→ Écart-type : {se:.2f}")
    print(f"→ IC 95%     : [{ci.iloc[0]:.2f}, {ci.iloc[1]:.2f}]")

# =========================================================================================
# 3. β PAR PÉRIODE — PanelOLS sur sous-périodes
# =========================================================================================


def _fit_panel_ols(sub: pd.DataFrame,
                   saison_cols: List[str], label: str) -> dict:
    """Ajuste un PanelOLS sur un sous-panel."""
    y = sub["consommation"]
    X = sub[["HDD"] + saison_cols]
    res = PanelOLS(y, X, entity_effects=True, time_effects=False).fit(
        cov_type="clustered", cluster_entity=True
    )
    ci = res.conf_int().loc["HDD"]
    return {
        "periode": label,
        "n": int(res.nobs),
        "beta_HDD": round(res.params["HDD"], 2),
        "beta_se": round(res.std_errors["HDD"], 2),
        "ci_low": round(ci.iloc[0], 2),
        "ci_high": round(ci.iloc[1], 2),
        "r2_within": round(res.rsquared, 4),
        "p_value": round(res.pvalues["HDD"], 4),
    }


def estimer_beta_par_periode(
    df_panel: pd.DataFrame,
    saison_cols: List[str],
    periodes: Dict[str, Tuple[str, str]] = PERIODES,
) -> pd.DataFrame:
    """Estime un β HDD par sous-période via PanelOLS."""
    rows = []
    for label, (start, end) in periodes.items():
        sub = filtrer_periode(df_panel, start, end)
        try:
            rows.append(_fit_panel_ols(sub, saison_cols, label))
        except Exception as e:
            rows.append({"periode": label, "erreur": str(e)})
    return pd.DataFrame(rows)

# =========================================================================================
# 4. β PAR RÉGION — OLS simple par entité
# =========================================================================================


def _fit_ols_region(
        g: pd.DataFrame, saison_cols: List[str], region: str) -> dict:
    """Ajuste un OLS simple sur les données d'une région."""
    y = g["consommation"]
    X = sm.add_constant(g[["HDD"] + saison_cols])
    res = sm.OLS(y, X, missing="drop").fit(cov_type="HC3")
    ci = res.conf_int().loc["HDD"]
    return {
        "region": region,
        "n": int(res.nobs),
        "beta_HDD": round(res.params["HDD"], 2),
        "beta_se": round(res.bse["HDD"], 2),
        "ci_low": round(ci[0], 2),
        "ci_high": round(ci[1], 2),
        "r2": round(res.rsquared, 4),
        "p_value": round(res.pvalues["HDD"], 4),
    }


def estimer_beta_par_region(
    df_panel: pd.DataFrame,
    saison_cols: List[str],
) -> pd.DataFrame:
    """Estime un β HDD par région via OLS simple (HC3)."""
    rows = []
    for region, g in df_panel.groupby(level="region"):
        g = g.dropna(subset=["consommation", "HDD"] + saison_cols)
        if len(g) < MIN_OBS:
            rows.append(
                {"region": region, "warning": f"n={len(g)} < {MIN_OBS}"})
            continue
        try:
            rows.append(_fit_ols_region(g, saison_cols, region))
        except Exception as e:
            rows.append({"region": region, "warning": str(e)})
    return (
        pd.DataFrame(rows)
        .sort_values("beta_HDD", ascending=False)
        .reset_index(drop=True)
    )

# =========================================================================================
# 5. β CROISÉ — région × période + matrice pivot
# =========================================================================================


def estimer_beta_croise(
    df_panel: pd.DataFrame,
    saison_cols: List[str],
    periodes: Dict[str, Tuple[str, str]] = PERIODES,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Estime un β HDD par région et par période via OLS simple."""
    rows = []
    for label, (start, end) in periodes.items():
        sub = filtrer_periode(df_panel, start, end)
        for region, g in sub.groupby(level="region"):
            g = g.dropna(subset=["consommation", "HDD"] + saison_cols)
            if len(g) < MIN_OBS:
                continue
            try:
                row = _fit_ols_region(g, saison_cols, region)
                row["periode"] = label
                rows.append(row)
            except Exception as e:
                rows.append(
                    {"periode": label, "region": region, "warning": str(e)})

    df_detail = pd.DataFrame(rows)
    labels = list(periodes.keys())

    df_pivot = (
        df_detail
        .pivot(index="region", columns="periode", values="beta_HDD")
        .reindex(columns=labels)
    )
    df_pivot["Δ% 2016→2024"] = (
        (df_pivot[labels[-1]] - df_pivot[labels[0]]) /
        df_pivot[labels[0]] * 100
    ).round(1)
    df_pivot = (
        df_pivot
        .assign(_mean=df_pivot[labels].mean(axis=1))
        .sort_values("_mean", ascending=False)
        .drop(columns="_mean")
    )
    return df_detail, df_pivot

# =========================================================================================
# PIPELINE PRINCIPAL
# =========================================================================================


def run_thermosensibilite(df_raw: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Exécute le pipeline complet d'estimation de thermosensibilité."""
    print("=" * 80)
    print("PIPELINE THERMOSENSIBILITÉ")
    print("=" * 80)

    df_panel = preparer_panel(df_raw)
    saison_cols = get_colonnes_saison(df_panel)
    print(
        f"\n[panel] {len(df_panel):,} obs | "
        f"{df_panel.index.get_level_values('region').nunique()} régions"
    )
    print(f"[panel] Saisons : {saison_cols}\n")

    print("─" * 80)
    print("MODÈLE GLOBAL")
    print("─" * 80)
    estimer_modele_global(df_panel, saison_cols)

    print("\n" + "─" * 80)
    print("β PAR PÉRIODE")
    print("─" * 80)
    df_beta_periode = estimer_beta_par_periode(df_panel, saison_cols)
    print(df_beta_periode.to_string(index=False))

    print("\n" + "─" * 80)
    print("β PAR RÉGION")
    print("─" * 80)
    df_beta_region = estimer_beta_par_region(df_panel, saison_cols)
    print(df_beta_region.to_string(index=False))

    print("\n" + "─" * 80)
    print("β CROISÉ — RÉGION × PÉRIODE")
    print("─" * 80)
    df_detail, df_pivot = estimer_beta_croise(df_panel, saison_cols)
    print(df_pivot.to_string())

    return {
        "panel": df_panel,
        "beta_periode": df_beta_periode,
        "beta_region": df_beta_region,
        "beta_croise_detail": df_detail,
        "beta_croise_pivot": df_pivot,
    }

# =========================================================================================
# POINT D'ENTRÉE
# =========================================================================================


if __name__ == "__main__":
    df_raw = charger_donnees()
    resultats = run_thermosensibilite(df_raw)

    df_panel = resultats["panel"]
    df_beta_periode = resultats["beta_periode"]
    df_beta_region = resultats["beta_region"]
    df_beta_croise_detail = resultats["beta_croise_detail"]
    df_beta_croise_pivot = resultats["beta_croise_pivot"]

    # Création du dossier 'data' s'il n'existe pas
    os.makedirs("data", exist_ok=True)

    # Sauvegarde des DataFrames en fichiers CSV
    df_beta_region.to_csv("data/beta_region.csv", sep=";", index=False)
    df_beta_periode.to_csv("data/beta_periode.csv", sep=";", index=False)
    df_beta_croise_pivot.reset_index().to_csv(
        "data/beta_croise.csv", sep=";", index=False)
