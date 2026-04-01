import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from dataclasses import dataclass

@dataclass
class ModelResult:
    periode: str
    region: str
    alpha: float
    beta: float
    r2: float
    mae: float
    n: int


def fit_hdd_model(df: pd.DataFrame, region: str, periode: str) -> ModelResult:
    """Régression Conso ~ HDD pour une région et période."""

    sub = df[df["region"] == region].dropna(subset=["HDD", "consommation"])

    # sécurité: colonne optionnelle
    if "is_weekend" in sub.columns:
        sub = sub[sub["is_weekend"] == False]

    # sécurité minimale dataset
    if len(sub) < 30:
        return ModelResult(
            periode=periode,
            region=region,
            alpha=np.nan,
            beta=np.nan,
            r2=np.nan,
            mae=np.nan,
            n=len(sub)
        )

    X = sub[["HDD"]].values
    y = sub["consommation"].values

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    return ModelResult(
        periode=periode,
        region=region,
        alpha=float(model.intercept_),
        beta=float(model.coef_[0]),
        r2=float(r2_score(y, y_pred)),
        mae=float(mean_absolute_error(y, y_pred)),
        n=len(sub)
    )


def fit_all_periodes(df: pd.DataFrame) -> pd.DataFrame:
    """β par région et période."""

    periodes = {
        "2016-2018": (2016, 2018),
        "2019-2020": (2019, 2020),
        "2021-2024": (2021, 2024),
    }

    results = []

    for label, (debut, fin) in periodes.items():
        sub = df[(df["annee"] >= debut) & (df["annee"] <= fin)]

        for region in sub["region"].dropna().unique():
            r = fit_hdd_model(sub, region, label)
            results.append(vars(r))

    return pd.DataFrame(results)


def fit_par_annee(df: pd.DataFrame) -> pd.DataFrame:
    """β annuel par région."""

    results = []

    for annee in sorted(df["annee"].dropna().unique()):
        sub = df[df["annee"] == annee]

        for region in sub["region"].dropna().unique():
            r = fit_hdd_model(sub, region, str(annee))
            results.append(vars(r))

    return pd.DataFrame(results)
