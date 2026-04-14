# 🌡️ Thermosensibilité de l'électricité en France

## 📌 Description

Ce projet vise à analyser la **thermosensibilité de la consommation électrique en France**, c'est-à-dire l'impact des variations de température sur la demande d'électricité.

Il s'inscrit dans une démarche de **data science complète**, incluant :
- acquisition de données
- traitement et enrichissement
- modélisation économétrique
- visualisation avancée
- validation statistique

---

## 🎯 Objectifs

- 📥 Collecter et exploiter des données climatiques et énergétiques  
- 📈 Modéliser la relation température ↔ consommation (OLS / PanelOLS)  
- 📊 Visualiser les résultats (graphiques, cartes interactives)  
- 🧪 Valider les modèles (tests économétriques)  
- ⚙️ Construire un pipeline reproductible et maintenable  

---

## 🧠 Pipeline Data Science

Le projet suit un pipeline structuré :

1. **Acquisition**  
   - Données Eco2Mix (électricité)  
   - Données météo  

2. **Traitement**  
   - Nettoyage et fusion des datasets  
   - Création des variables (HDD, saison, etc.)

3. **Visualisation**  
   - Analyse exploratoire  
   - Graphiques et cartes interactives  

4. **Modélisation**  
   - Régressions OLS / PanelOLS  
   - Estimation des coefficients de thermosensibilité  

5. **Audit économétrique**  
   - Stationnarité  
   - Test de Hausman  
   - Multicolinéarité (VIF)

---

## 🗂️ Structure du projet

````

thermosensibilite-electricite-france/
│
├── data/                  # Données brutes et transformées
├── src/                   # Code source principal
│   ├── preprocessing.py
│   ├── model.py
│   ├── visualization.py
│   ├── eda.py
│   └── ...
│
├── audit/                 # Tests économétriques
├── tests/                 # Tests unitaires
├── notebooks/             # Analyses exploratoires
├── requirements.txt       # Dépendances
├── main.py                # Pipeline principal
└── README.md

````

---

## ⚙️ Installation

### 1. Cloner le projet

```bash
git clone https://forge.univ-lyon1.fr/p2400148/thermosensibilite-electricite-france.git
cd thermosensibilite-electricite-france
````

### 2. Créer un environnement virtuel

```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 🚀 Utilisation

Lancer le pipeline complet :

```bash
python main.py
```

Le pipeline exécute automatiquement :

* le preprocessing
* la modélisation
* l’audit économétrique
* la génération de visualisations

---

## 📊 Visualisations

Le projet inclut :

* 📈 Scatter température vs consommation
* ❄️ Analyse hiver vs été
* 🗺️ Carte interactive des données
* 🔥 Heatmap des coefficients β
* 📊 Graphiques par région et période

---

## 🧪 Qualité du code

Le projet suit des standards professionnels :

* ✅ PEP8 (Black)
* ✅ Typage (mypy)
* ✅ Tests unitaires (`unittest`)
* ✅ Linting (`pycodestyle`)

### Vérification

```bash
black .
pycodestyle .
python -m unittest
```

---

## 🔄 Workflow Git

* Branche principale : `main`
* Développement par features :

  * `feature/modelisation`
  * `feature/visualisation`
  * `feature/reporting`

### Bonnes pratiques :

* ✔ Merge Request obligatoire
* ✔ Suppression des branches après merge
* ✔ Commits clairs (conventional commits)

---

## 📈 Résultats attendus

* Estimation de la thermosensibilité électrique
* Analyse régionale et temporelle
* Visualisations exploitables
* Modèle économétrique validé

---

## 👥 Équipe

Projet réalisé dans le cadre du Master DARM / M2ES.

* 👤 Cheick Seko BAKAYOKO
* 👤 Abdoul Barik ASSOUMANA
* 👤 Elavagnon Mathias Adjedjogo
* 👤 Primos Apélété ATTISSO

---

## 🚀 Roadmap

* [x] Acquisition des données
* [x] Préprocessing
* [x] Modélisation
* [x] Visualisation
* [x] Tests économétriques
* [x] Reporting HTML
* [x] Dashboard interactif

---

## 📜 Licence

Projet académique – usage pédagogique.
