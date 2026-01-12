# 📋 CHANGELOG - TFE Détection Pathologies Pulmonaires

## [5.0] - Décembre 2025

### 🎯 Thème : Centralisation et Rigueur Scientifique

Cette version majeure restructure entièrement l'architecture pour garantir la cohérence, la traçabilité et l'honnêteté intellectuelle du projet.

---

### ✨ Nouveautés Majeures

#### 1. Architecture Centralisée (`config.py`)

**`config.py` devient la source unique de vérité** pour tout le projet :

- `Paths` : Tous les chemins centralisés
- `MetricNames` : Noms standardisés des métriques (15 constantes)
- `ExpectedResults` : Valeurs attendues basées sur la littérature

```python
from modules.config import Paths, MetricNames, ExpectedResults
```

#### 2. Système Attendu vs Réel

Nouvelle architecture en 3 couches pour la transparence scientifique :

| Couche | Fichier | Rôle |
|--------|---------|------|
| Définition | `config.py` | `ExpectedResults` avec sources littérature |
| Export | `export_helper.py` | `add_metric_with_comparison()` |
| Affichage | `app_dashboard.py` | Visualisation attendu vs réel |

```python
# Nouveau : Export avec comparaison automatique
exporter.add_metric_with_comparison(
    MetricNames.ACCURACY_TEST,
    94.79,
    "RESNET50"
)
# ✅ accuracy_test: 94.79% (attendu: 94.0%, delta: +0.79%)
```

#### 3. Validation Biais par Masquage

Nouveaux notebooks pour valider que les modèles détectent les vraies pathologies :

- `03a_ML_Classique.ipynb` : Images brutes
- `03b_ML_Classique_Masked.ipynb` : Images masquées (poumons isolés)

**Seuil de robustesse** : Delta < 3% = modèle fiable

#### 4. Dashboard Amélioré (8 pages)

- **Page Résultats** : Tableau comparatif attendu vs réel
- **Page Validation Biais** : Graphique des deltas avec seuil
- **Sources** : Références littérature pour chaque valeur attendue
- **Note méthodologique** : Transparence scientifique

---

### 🔧 Améliorations Techniques

#### Modules Refactorisés

| Module | Changement |
|--------|------------|
| `config.py` | +300 lignes : `MetricNames`, `ExpectedResults` |
| `export_helper.py` | +80 lignes : `add_metric_with_comparison()` |
| `cache_helper.py` | Import `Paths` au lieu de `_find_project_root()` |
| `model_helper.py` | Import `Paths` au lieu de `_find_project_root()` |
| `__init__.py` | Export `MetricNames`, `ExpectedResults` |

#### Suppression Code Dupliqué

Fonction `_find_project_root()` supprimée de tous les helpers → utilisation centralisée de `Paths.ROOT`

#### Dashboard

- 14 corrections dépréciations Streamlit (`use_container_width` → `width='stretch'`)
- Correction affichage titres dans sidebar
- Correction chemins relatifs des images

---

### 🐛 Corrections

| Bug | Solution |
|-----|----------|
| Masques RGB au lieu de grayscale | Conversion automatique 3D → 2D |
| Images non trouvées dashboard | Correction `relative_path` dans export |
| Titres dupliqués sidebar | Mapping `NOTEBOOK_TITLES` |
| Dépréciations Streamlit | 14 occurrences corrigées |

---

### 📁 Structure Fichiers V5

```
TFE_V5/
├── modules/
│   ├── config.py          # Paths + MetricNames + ExpectedResults ⭐
│   ├── export_helper.py   # + add_metric_with_comparison() ⭐
│   ├── cache_helper.py
│   ├── model_helper.py
│   └── __init__.py
├── notebooks/
│   ├── 03a_ML_Classique.ipynb        # Nouveau ⭐
│   └── 03b_ML_Classique_Masked.ipynb # Nouveau ⭐
├── docs/
│   ├── API_COMPLETE.md    # 38 méthodes documentées
│   └── CONVENTIONS.md     # Standards V5
└── app_dashboard.py       # 8 pages avec validation biais ⭐
```

---

### 📊 Métriques Standardisées (MetricNames)

```python
# Comptages
TOTAL_IMAGES, TRAIN_IMAGES, VAL_IMAGES, TEST_IMAGES

# Performance
ACCURACY_TRAIN, ACCURACY_VAL, ACCURACY_TEST
F1_MACRO, F1_WEIGHTED, PRECISION_MACRO, RECALL_MACRO

# Validation biais
ACCURACY_TEST_MASKED, DELTA_MASK

# Entraînement
TRAIN_TIME, EPOCHS, BEST_EPOCH
```

---

### 📈 Valeurs Attendues (ExpectedResults)

| Modèle | Accuracy Attendue | Source |
|--------|-------------------|--------|
| RANDOM_FOREST | ~65% ±8% | Baseline ML HOG/LBP |
| SVM | ~68% ±8% | SVM linéaire sur HOG |
| CNN_CUSTOM | ~82% ±5% | CNN sans pré-entraînement |
| RESNET50 | ~94% ±3% | Wang et al., 2020 |

---

### ⚠️ Breaking Changes

1. **Imports** : Ajouter `MetricNames`, `ExpectedResults` depuis `config`
2. **Export métriques** : Préférer `add_metric_with_comparison()` à `add_metric()`
3. **Notebooks ML** : Séparés en 03a (brut) et 03b (masqué)

---

### 📚 Migration V4 → V5

```python
# V4
exporter.add_metric("Test Accuracy", 94.79, "%")

# V5
from modules.config import MetricNames
exporter.add_metric_with_comparison(
    MetricNames.ACCURACY_TEST,
    94.79,
    "RESNET50"
)
```

---

## [4.x] - Novembre 2025

Version de standardisation initiale avec :
- Modules `config`, `export_helper`, `cache_helper`
- Dashboard Streamlit basique
- Notebooks 00-06

---

## [3.x] - Octobre 2025

Implémentation ResNet50 avec transfer learning.

---

## [2.x] - Septembre 2025

Exploration ML classique (Random Forest, SVM).

---

## [1.x] - Août 2025

Exploration des données (EDA) et preprocessing initial.

---

**Auteurs** : Benjamin, Payam, Dominique  
**Projet** : Master AI & Data Science - DataScientest 2024-25
