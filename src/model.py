from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import statsmodels.api as sm

PROCESSED = Path("data/processed")
PANEL_PARQUET = PROCESSED / "panel_journalier.parquet"
PANEL_CSV = PROCESSED / "panel_journalier.csv"

OUT_REGION = PROCESSED / "thermosensibilite_par_region.csv"
OUT_PERIOD = PROCESSED / "thermosensibilite_par_periode.csv"
OUT_GLOBAL = PROCESSED / "thermosensibilite_globale.csv"


@dataclass(frozen=True)
class FitResult:
    alpha: float
    beta: float
    r2: float
    n: int


def load_panel() -> pd.DataFrame:
    if PANEL_PARQUET.exists():
        df = pd.read_parquet(PANEL_PARQUET)
    elif PANEL_CSV.exists():
        df = pd.read_csv(PANEL_CSV)
    else:
        raise FileNotFoundError("Aucun panel trouvé dans data/processed/")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date", "region", "consumption_mw", "hdd"])


def fit_ols(df: pd.DataFrame) -> FitResult:
    if df.empty:
        return FitResult(alpha=float("nan"), beta=float("nan"), r2=float("nan"), n=0)

    y = df["consumption_mw"]
    X = sm.add_constant(df["hdd"])
    model = sm.OLS(y, X, missing="drop").fit()

    return FitResult(
        alpha=float(model.params.get("const", float("nan"))),
        beta=float(model.params.get("hdd", float("nan"))),
        r2=float(model.rsquared),
        n=int(model.nobs),
    )


def fit_global(panel: pd.DataFrame) -> pd.DataFrame:
    res = fit_ols(panel)
    return pd.DataFrame([{
        "alpha": res.alpha,
        "beta": res.beta,
        "r2": res.r2,
        "n": res.n,
    }])


def fit_by_region(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, g in panel.groupby("region"):
        res = fit_ols(g)
        rows.append({
            "region": region,
            "alpha": res.alpha,
            "beta": res.beta,
            "r2": res.r2,
            "n": res.n,
        })
    return pd.DataFrame(rows).sort_values("beta", ascending=False)


def fit_by_period(panel: pd.DataFrame, periods: Dict[str, Tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for name, (start, end) in periods.items():
        g = panel[(panel["date"] >= start) & (panel["date"] <= end)]
        res = fit_ols(g)
        rows.append({
            "period": name,
            "start": start,
            "end": end,
            "alpha": res.alpha,
            "beta": res.beta,
            "r2": res.r2,
            "n": res.n,
        })
    return pd.DataFrame(rows)


def main() -> None:
    panel = load_panel()

    print(f"[model] Panel chargé : {len(panel):,} lignes")
    print(f"[model] Période : {panel['date'].min().date()} -> {panel['date'].max().date()}")
    print(f"[model] Régions : {panel['region'].nunique()}")

    # Global
    global_df = fit_global(panel)
    global_df.to_csv(OUT_GLOBAL, index=False)
    print("[model] OK -> thermosensibilite_globale.csv")

    # Par région
    region_df = fit_by_region(panel)
    region_df.to_csv(OUT_REGION, index=False)
    print("[model] OK -> thermosensibilite_par_region.csv")

    # Par période
    periods = {
        "2018-2019": ("2018-01-01", "2019-12-31"),
        "2020-2021": ("2020-01-01", "2021-12-31"),
        "2022-2024": ("2022-01-01", "2024-12-31"),
    }
    period_df = fit_by_period(panel, periods)
    period_df.to_csv(OUT_PERIOD, index=False)
    print("[model] OK -> thermosensibilite_par_periode.csv")

    print("\n[model] Résultat global")
    print(global_df.to_string(index=False))

    print("\n[model] Top 10 régions par beta")
    print(region_df.head(10).to_string(index=False))

    print("\n[model] Par période")
    print(period_df.to_string(index=False))


if __name__ == "__main__":
    main()