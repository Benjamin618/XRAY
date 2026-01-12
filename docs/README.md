# TFE V5 - Détection de Pathologies Pulmonaires

**Deep Learning appliqué à l'imagerie médicale**

Master AI & Data Science - DataScientest 2024-25

---

## 🎯 Objectif

Développer un système automatisé de détection et classification de pathologies pulmonaires à partir de radiographies thoraciques (X-Ray), capable de distinguer 4 catégories :

- **COVID-19** : Infection virale SARS-CoV-2
- **Lung Opacity** : Opacités pulmonaires diverses  
- **Normal** : Radiographie saine
- **Viral Pneumonia** : Pneumonie virale (non-COVID)

**Objectif scientifique** : Valider que le modèle détecte les vraies pathologies et non les artefacts d'équipement médical (validation par masquage des poumons).

---

## 📊 Résultats Clés

| Modèle | Accuracy | Attendu | Delta Masque | Interprétation |
|--------|----------|---------|--------------|----------------|
| Random Forest + HOG | 79.97% | ~65% | -7.07% | ⚠️ Sensible aux artefacts |
| SVM + HOG | 80.48% | ~68% | -8.62% | ⚠️ Sensible aux artefacts |
| CNN Custom | ~82% | ~82% | TBD | En cours de validation |
| **ResNet50** | **94.79%** | ~94% | **< 3%** | ✅ **Robuste aux biais** |

### Validation Biais (Delta Masque)

Le **Delta Masque** mesure la différence de performance entre images brutes et images masquées (poumons isolés) :

| Delta | Interprétation |
|-------|----------------|
| < 3% | ✅ Modèle robuste - détecte vraies pathologies |
| 3-5% | ⚠️ Sensibilité modérée aux artefacts |
| > 5% | ❌ Modèle utilise artefacts équipement |

---

## 🚀 Installation Rapide

```bash
# 1. Cloner
git clone <repo-url>
cd TFE_V5

# 2. Environnement virtuel
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# 3. Dépendances
pip install -r requirements.txt

# 4. Vérification
python check_install.py

# 5. Dashboard
streamlit run app_dashboard.py
```

📖 Guide détaillé : [INSTALLATION.md](INSTALLATION.md)

---

## 📁 Structure du Projet

```
TFE_V5/
├── app_dashboard.py          # Dashboard Streamlit (8 pages)
├── check_install.py          # Vérification installation
├── requirements.txt
│
├── modules/                  # 🔧 Modules Python
│   ├── config.py             # Paths, MetricNames, ExpectedResults
│   ├── export_helper.py      # IncrementalExporter
│   ├── cache_helper.py       # NotebookCache
│   ├── auto_analysis.py      # AutoAnalyzer
│   └── model_helper.py       # save_model, load_model
│
├── notebooks/                # 📓 Pipeline ML
│   ├── 00_Setup.ipynb
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03a_ML_Classique.ipynb       # Images brutes
│   ├── 03b_ML_Classique_Masked.ipynb # Images masquées
│   ├── 04_CNN.ipynb
│   └── 05_ResNet50.ipynb
│
├── docs/                     # 📚 Documentation
│   ├── API_COMPLETE.md       # Référence API (38 méthodes)
│   └── CONVENTIONS.md        # Standards du projet
│
├── docs_auto/                # Documentation auto-générée
├── models/                   # Modèles entraînés (.pth)
├── outputs/                  # Sorties notebooks
│   ├── figures/
│   ├── cache/
│   └── results/
└── data/                     # Dataset (non versionné)
```

---

## 🔬 Nouveautés V5

### Architecture Centralisée

`config.py` est la **source unique de vérité** pour :
- `Paths` : Tous les chemins du projet
- `MetricNames` : Noms standardisés des métriques
- `ExpectedResults` : Valeurs attendues (littérature) avec comparaison automatique

### Système Attendu vs Réel

```python
from modules.config import MetricNames, ExpectedResults

# Export avec comparaison automatique
exporter.add_metric_with_comparison(
    MetricNames.ACCURACY_TEST,
    94.79,
    "RESNET50"
)
# ✅ accuracy_test: 94.79% (attendu: 94.0%, delta: +0.79%)
```

### Dashboard Intelligent

- Affichage valeurs **attendues** (hypothèses) vs **réelles** (mesurées)
- Page validation biais avec seuils visuels
- Transparence scientifique garantie

---

## 📓 Notebooks

Exécuter dans l'ordre :

| # | Notebook | Description | Temps |
|---|----------|-------------|-------|
| 00 | Setup | Configuration environnement | 1 min |
| 01 | EDA | Exploration des données | 5 min |
| 02 | Preprocessing | Prétraitement et splits | 10 min |
| 03a | ML Classique | RF & SVM sur images brutes | 15 min |
| 03b | ML Classique Masked | RF & SVM sur images masquées | 15 min |
| 04 | CNN | CNN custom 8 couches | 45 min |
| 05 | ResNet50 | Transfer Learning | 30 min |

---

## 👥 Équipe

| Membre | Contribution |
|--------|--------------|
| Benjamin | Data Science & ML |
| Payam | Deep Learning & Vision |
| Dominique | Architecture & Intégration |

*Équipe sur pied d'égalité - pas de hiérarchie*

---

## 🛠 Technologies

- **Python 3.10+** (3.11/3.12 recommandé)
- **PyTorch** - Deep Learning
- **Streamlit** - Dashboard
- **scikit-learn** - ML classique
- **OpenCV** - Traitement d'images

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [INSTALLATION.md](INSTALLATION.md) | Guide d'installation complet |
| [docs/CONVENTIONS.md](docs/CONVENTIONS.md) | Standards et bonnes pratiques |
| [docs/API_COMPLETE.md](docs/API_COMPLETE.md) | Référence API (38 méthodes) |

---

## 📖 Références

- **Dataset** : [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) - 21,165 images
- **ResNet** : He et al., "Deep Residual Learning for Image Recognition", 2015
- **Grad-CAM** : Selvaraju et al., "Grad-CAM: Visual Explanations", 2017
- **Wang et al., 2020** : COVID-Net - ResNet50 ~94% accuracy

---

## 📜 Licence

Projet académique - Master AI & Data Science - DataScientest 2024-25

---

**Version** : 5.0  
**Dernière mise à jour** : Décembre 2025
