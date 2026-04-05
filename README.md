# 🌡️ Thermosensibilité de l'électricité en France

## 📌 Description

Ce projet vise à analyser la **thermosensibilité de la consommation électrique en France**, c'est-à-dire l'impact des variations de température sur la demande d'électricité.

L'objectif est de :
- Étudier la relation entre température et consommation
- Produire des visualisations pertinentes
- Développer un pipeline de traitement de données reproductible
- Appliquer les bonnes pratiques en data science (structuration, versioning, fiabilité)

---

## 📊 Objectifs

- 📥 Collecter et exploiter des données climatiques et énergétiques  
- 📈 Analyser les tendances (régression, corrélations, saisonnalité)  
- 📉 Visualiser les résultats (graphiques, cartes, indicateurs)  
- ⚙️ Développer un code structuré et réutilisable  
- 🔁 Travailler en collaboration via GitLab (branches, merge requests)

---
## 🗂️ Structure du projet
```
thermosensibilite-electricite-france/
│
├── data/              # Données brutes et transformées
├── scripts/           # Scripts Python (analyse, visualisation)
├── notebooks/         # Analyses exploratoires (Jupyter)
├── results/           # Graphiques et résultats générés
├── requirements.txt   # Dépendances Python
└── README.md
```

👉 Le code est structuré en modules pour favoriser :
- la lisibilité
- la réutilisation
- la maintenabilité

---

## ⚙️ Installation

### 1. Cloner le projet
```bash
git clone https://forge.univ-lyon1.fr/p2400148/thermosensibilite-electricite-france.git
cd thermosensibilite-electricite-france
```

### 2. Créer un environnement virtuel
```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

---

## 🚀 Utilisation

Exemple d'exécution d'un script :
```bash
python scripts/analyse.py
```

Le script doit :

* générer une visualisation
* afficher :

  1. le nom du fichier généré
  2. une description du graphique

---

## 🔬 Méthodologie

* Nettoyage et transformation des données (pandas)
* Agrégation temporelle (journalière, annuelle)
* Analyse statistique (régression linéaire)
* Visualisation (matplotlib)

---

## 🔄 Workflow Git

* Branche principale : `main`
* Développement par fonctionnalités :

  * `feature/visualisation`
  * `feature/modelisation`
* Utilisation des **merge requests** pour valider les contributions

Bonnes pratiques :

* commits clairs et fréquents
* ne pas modifier l'historique partagé
* travailler sur des branches dédiées

---

## 🧪 Qualité du code

Le projet suit les bonnes pratiques Python :

* ✅ PEP8 (formatage du code)
* ✅ Type hinting
* ✅ Documentation (docstrings)
* ✅ Tests unitaires (unittest)

Exemple :
```bash
pycodestyle scripts/
python -m unittest
```

👉 Ces pratiques améliorent la fiabilité et la maintenabilité du code

---

## 📈 Résultats attendus

* Graphiques d'évolution des températures
* Corrélation température / consommation
* Estimation de la thermosensibilité
* Indicateurs exploitables pour l'analyse énergétique

---

## 👥 Équipe

Projet réalisé dans le cadre du Master DARM / M2ES.

* 👤 Cheick Bakayoko
* 👤 Abdoul Barik 
* 👤 Mathias Elavagnon
* 👤 Atisso Primos

---

## 📌 Roadmap

* [ ] Collecte des données
* [ ] Nettoyage et préparation
* [ ] Analyse exploratoire
* [ ] Modélisation
* [ ] Visualisation avancée
* [ ] Rapport final

---

## 📜 Licence

Projet académique – usage pédagogique.