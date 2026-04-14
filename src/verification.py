"""
model.py
Modélisation de la thermosensibilité de la consommation électrique
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from Config import FICHIER_FINAL

# -------------------------------
# 1️⃣ Charger le dataset
# -------------------------------
df = pd.read_csv(FICHIER_FINAL, sep=";")
df["date"] = pd.to_datetime(df["date"])

# -------------------------------
# 2️⃣ Régression linéaire globale (HDD -> consommation)
# -------------------------------
X = df[["HDD"]]
y = df["consommation"]

model = LinearRegression()
model.fit(X, y)

alpha_global = model.intercept_
beta_global = model.coef_[0]
r2_global = model.score(X, y)

print(f"===== RÉSULTAT GLOBAL =====")
print(
    f"α = {alpha_global:.2f}, β = {beta_global:.2f}" +
    f" MW/°C, R² = {r2_global:.2f}"
)

# -------------------------------
# 3️⃣ Régression par période (5 périodes)
# -------------------------------
periodes = [
    (2016, 2017),
    (2018, 2019),
    (2020, 2021),
    (2022, 2023),
    (2024, 2025),
]
resultats_periode = []

for start, end in periodes:
    df_period = df[(df["date"].dt.year >= start) & (df["date"].dt.year <= end)]
    Xp = df_period[["HDD"]]
    yp = df_period["consommation"]
    model.fit(Xp, yp)
    beta = model.coef_[0]
    resultats_periode.append({"periode": f"{start}-{end}", "beta": beta})
    print(f"{start}-{end}: β = {beta:.2f} MW/°C")

df_periode = pd.DataFrame(resultats_periode)

# Graphique β par période
plt.figure(figsize=(8, 5))
sns.barplot(x="periode", y="beta", data=df_periode, palette="coolwarm")
plt.ylabel("β (MW/°C)")
plt.title("Évolution de la thermosensibilité par période")
plt.show()

# -------------------------------
# 4️⃣ Régression par région
# -------------------------------
regions = df["region"].unique()
resultats_region = []

plt.figure(figsize=(12, 6))
for reg in regions:
    df_reg = df[df["region"] == reg]
    Xr = df_reg[["HDD"]]
    yr = df_reg["consommation"]
    model.fit(Xr, yr)
    beta = model.coef_[0]
    resultats_region.append({"region": reg, "beta": beta})

df_region = pd.DataFrame(resultats_region)

# Graphique β par région
plt.figure(figsize=(14, 6))
sns.barplot(x="region", y="beta", data=df_region, palette="viridis")
plt.xticks(rotation=45)
plt.ylabel("β (MW/°C)")
plt.title("Thermosensibilité par région")
plt.show()

# -------------------------------
# 5️⃣ Nuage de points + régression globale
# -------------------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(x="HDD", y="consommation", data=df, alpha=0.3)
plt.plot(df["HDD"], model.predict(df[["HDD"]]), color="red", linewidth=2)
plt.xlabel("HDD (°C)")
plt.ylabel("Consommation (MW)")
plt.title("HDD vs Consommation avec ligne de régression")
plt.show()
