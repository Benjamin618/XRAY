# 🫁 TFE - Détection de pathologies pulmonaires par Deep Learning

Classification automatique de radiographies thoraciques en 4 classes :
- **COVID-19**
- **Lung Opacity** (opacités pulmonaires)
- **Normal**
- **Viral Pneumonia**

---

## 📊 Résultats

| Modèle | Accuracy | Robustesse (Δ) | Verdict |
|--------|----------|----------------|---------|
| Random Forest | 79.97% | -7.07% | ❌ Biaisé |
| SVM | 80.48% | -8.62% | ❌ Biaisé |
| CNN Custom | 81.10% | Non testé | — |
| **ResNet50** | **95.17%** | **-2.66%** | ✅ Robuste |

---

## 🚀 Lancer le Dashboard (SANS relancer les notebooks)

> **Tout est pré-calculé !** Les modèles entraînés et les résultats sont inclus dans le repo.
> Vous n'avez **PAS** besoin de GPU ni de relancer les notebooks.

### Prérequis
- Python 3.9 ou supérieur
- Pas besoin de GPU (fonctionne en CPU)

### Installation

```bash
# 1. Cloner le repo (si pas déjà fait)
git clone https://github.com/DataScientest-Studio/mar25cds_x_ray.git
cd mar25cds_x_ray/notebooks/dom/TFE\ -\ V5

# 2. Créer un environnement virtuel
python -m venv venv

# 3. Activer l'environnement
# Windows :
venv\Scripts\activate
# Linux/Mac :
source venv/bin/activate

# 4. Installer les dépendances
pip install -r requirements.txt
```

### Lancer le dashboard

```bash
streamlit run app_dashboard.py
```

Le dashboard s'ouvre automatiquement à l'adresse `http://localhost:8501`

---

## ⚡ Ce qui est inclus (prêt à l'emploi)

| Élément | Description | Localisation |
|---------|-------------|--------------|
| **Modèles entraînés** | ResNet50 brut + masqué | `models/*.pth` |
| **Résultats pré-calculés** | Métriques, historiques | `outputs/cache/` |
| **Figures** | Confusion matrices, Grad-CAM, SHAP | `figures/` |
| **Documentation auto** | Rapports générés | `docs_auto/` |

### ❌ Ce qui N'EST PAS inclus (trop volumineux)

| Élément | Taille | Comment l'obtenir |
|---------|--------|-------------------|
| Dataset original | ~3 GB | [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) |
| Environnement virtuel | ~5 GB | `pip install -r requirements.txt` |
| Caches `.npz` | ~4 GB | Relancer les notebooks (optionnel) |

---

## 🖥️ Utilisation sans GPU

Le dashboard détecte automatiquement si un GPU est disponible.
Sans GPU, les modèles tournent en CPU — plus lent mais fonctionnel.

**Temps estimés (CPU) :**
| Fonctionnalité | Temps |
|----------------|-------|
| Affichage des résultats | Instantané ✅ |
| Prédiction simple | ~1-2 secondes |
| Grad-CAM | ~5-10 secondes/image |

---

## 📁 Structure du projet

```
TFE - V5/
├── app_dashboard.py      # 🎯 Dashboard Streamlit (POINT D'ENTRÉE)
├── modules/              # Modules Python
│   ├── config.py         # Configuration et chemins
│   ├── model_helper.py   # Chargement des modèles
│   └── ...
├── models/               # Modèles pré-entraînés ✅
│   ├── resnet50_best.pth
│   └── resnet50_masked_best.pth
├── notebooks/            # Notebooks Jupyter (pour référence)
├── outputs/              # Résultats pré-calculés ✅
├── figures/              # Visualisations ✅
├── docs/                 # Documentation
└── requirements.txt      # Dépendances Python
```

---

## 📓 Notebooks (optionnel - pour reproduire les expériences)

Si vous voulez relancer les expériences :

| Notebook | Description | Durée estimée |
|----------|-------------|---------------|
| `00_Setup.ipynb` | Vérification installation | 1 min |
| `01_EDA.ipynb` | Exploration des données | 5 min |
| `02_Preprocessing.ipynb` | Prétraitement | 10 min |
| `03a_ML_Classique.ipynb` | Random Forest, SVM | 15 min |
| `03b_ML_Classique_Masked.ipynb` | ML sur images masquées | 15 min |
| `04_CNN.ipynb` | CNN custom | 30 min (GPU) |
| `05_ResNet50.ipynb` | Transfer Learning | 70 min (GPU) |
| `05b_ResNet50_Masked.ipynb` | ResNet50 masqué | 70 min (GPU) |

⚠️ **Note** : Les notebooks 04 et 05 nécessitent un GPU pour un temps raisonnable.

---

## 👥 Équipe

- Benjamin
- Dominique
- Payam

---

## 📄 Licence

Projet académique - DataScientest - Master AI & Data Science - 2025
