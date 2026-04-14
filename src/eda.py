"""
exploration.py
Analyse exploratoire des données (EDA) et vagues de froid
Version avec matrice de corrélation.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import FICHIER_FINAL

# -------------------------------
# 1️ Charger le dataset final
# -------------------------------
df = pd.read_csv(FICHIER_FINAL, sep=";")
df["date"] = pd.to_datetime(df["date"])

# -------------------------------
# 2️ Vérifier les données
# -------------------------------
print("===== INFO DU DATASET =====")
print(df.info())

print("\n===== STATISTIQUES DESCRIPTIVES =====")
print(df.describe())

print("\n===== VALEURS MANQUANTES =====")
print(df.isna().sum())

print("\n===== NOMBRE DE LIGNES PAR REGION =====")
print(df.groupby("region").size())

# -------------------------------
# 3️ Statistiques descriptives ciblées
# -------------------------------
print("\n===== Moyenne, min, max consommation & temperature =====")
print(df[["consommation", "temperature"]].agg(["mean", "min", "max"]))

# -------------------------------
# 4️ Histogrammes
# -------------------------------
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df["temperature"], bins=30, kde=True, color="skyblue")
plt.title("Histogramme des températures")
plt.xlabel("Température (°C)")

plt.subplot(1, 2, 2)
sns.histplot(df["HDD"], bins=30, kde=True, color="salmon")
plt.title("Histogramme des HDD")
plt.xlabel("HDD (°C)")
plt.tight_layout()
plt.show()

# -------------------------------
# 5️ Nuages de points
# -------------------------------
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x="temperature", y="consommation", data=df, alpha=0.3)
plt.title("Température vs Consommation")
plt.xlabel("Température (°C)")
plt.ylabel("Consommation (MW)")

plt.subplot(1, 2, 2)
sns.scatterplot(x="HDD", y="consommation", data=df, alpha=0.3, color="red")
plt.title("HDD vs Consommation")
plt.xlabel("HDD (°C)")
plt.ylabel("Consommation (MW)")

plt.tight_layout()
plt.show()

# -------------------------------
# 6️ Boxplots par région
# -------------------------------
plt.figure(figsize=(14, 6))
sns.boxplot(x="region", y="consommation", data=df)
plt.xticks(rotation=45)
plt.title("Distribution de la consommation par région")
plt.ylabel("Consommation (MW)")
plt.show()

# -------------------------------
# 7️ Analyse des vagues de froid
# -------------------------------
vagues_froid = df[df["temperature"] < 5].copy()
vagues_froid["jour_semaine"] = vagues_froid["date"].dt.dayofweek
vagues_froid["type_jour"] = vagues_froid["jour_semaine"].apply(
    lambda x: "week-end" if x >= 5 else "semaine"
)

print("\n===== VAGUES DE FROID =====")
print(vagues_froid[["date", "region", "temperature", "consommation"]].head())
print("\nConsommation moyenne pendant les vagues de froid :")
print(vagues_froid["consommation"].mean())

cons_par_type = vagues_froid.groupby("type_jour")["consommation"].mean()
print("\nConsommation moyenne vagues de froid (semaine vs week-end) :")
print(cons_par_type)

plt.figure(figsize=(6, 4))
sns.barplot(
    x="type_jour", y="consommation", data=vagues_froid, palette="coolwarm"
)
plt.title("Consommation moyenne pendant vagues de froid")
plt.ylabel("Consommation (MW)")
plt.show()

# -------------------------------
# 8️ Matrice de corrélation
# -------------------------------
cols_corr = ["consommation", "nucleaire", "solaire", "temperature", "HDD"]
corr_matrix = df[cols_corr].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1
)
plt.title("Matrice de corrélation entre consommation, énergie et température")
plt.show()
