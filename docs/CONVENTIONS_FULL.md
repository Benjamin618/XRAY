# 📋 CONVENTIONS PROJET TFE V5

**⚠️ LIRE CE FICHIER AVANT TOUTE MODIFICATION DE NOTEBOOK**

**Version:** 5.0  
**Dernière mise à jour:** 02/12/2025

---

## 🎯 Principe Fondamental

**`config.py` est la SOURCE UNIQUE DE VÉRITÉ** pour :
- Tous les chemins (`Paths`)
- Les noms de métriques (`MetricNames`)
- Les valeurs attendues (`ExpectedResults`)
- Les paramètres globaux

**NE JAMAIS** dupliquer ces informations ailleurs.

---

## 📊 Noms Standardisés des Métriques

**TOUJOURS utiliser `MetricNames` pour garantir la cohérence :**

```python
from modules.config import MetricNames

# ✅ BON - Utilise le nom standardisé
exporter.add_metric(MetricNames.ACCURACY_TEST, 94.79)

# ❌ MAUVAIS - Nom arbitraire
exporter.add_metric("Test Accuracy", 94.79)
exporter.add_metric("acc_test", 94.79)
```

### Métriques Disponibles

| Constante | Valeur | Usage |
|-----------|--------|-------|
| `TOTAL_IMAGES` | "total_images" | Nombre total d'images |
| `TRAIN_IMAGES` | "train_images" | Images d'entraînement |
| `VAL_IMAGES` | "val_images" | Images de validation |
| `TEST_IMAGES` | "test_images" | Images de test |
| `ACCURACY_TRAIN` | "accuracy_train" | Accuracy sur train |
| `ACCURACY_VAL` | "accuracy_val" | Accuracy sur validation |
| `ACCURACY_TEST` | "accuracy_test" | Accuracy sur test |
| `F1_MACRO` | "f1_macro" | F1-score macro |
| `F1_WEIGHTED` | "f1_weighted" | F1-score pondéré |
| `ACCURACY_TEST_MASKED` | "accuracy_test_masked" | Accuracy images masquées |
| `DELTA_MASK` | "delta_mask" | Delta brut - masqué |

---

## 🔬 Valeurs Attendues et Comparaison

**Le système V5 distingue clairement ATTENDU vs RÉEL :**

```python
from modules.config import MetricNames, ExpectedResults
from modules.export_helper import init_incremental_export

exporter = init_incremental_export("05_ResNet50")

# ✅ BON - Export avec comparaison automatique
exporter.add_metric_with_comparison(
    MetricNames.ACCURACY_TEST,  # Nom standardisé
    94.79,                      # Valeur réelle mesurée
    "RESNET50"                  # Modèle pour comparaison
)
# Sortie: ✅ accuracy_test: 94.79% (attendu: 94.0%, delta: +0.79%)

# ❌ MAUVAIS - Export simple sans comparaison
exporter.add_metric("accuracy", 94.79)
```

### Modèles Disponibles pour Comparaison

- `RANDOM_FOREST` / `RANDOM_FOREST_MASKED`
- `SVM` / `SVM_MASKED`
- `CNN_CUSTOM` / `CNN_CUSTOM_MASKED`
- `RESNET50` / `RESNET50_MASKED`

---

## 🔧 API IncrementalExporter

### ✅ Méthodes Disponibles

```python
# Texte & Sections
exporter.add_section(title, content)
exporter.add_text(title, content)  # Alias de add_section

# Métriques
exporter.add_metric(name, value, unit="", description="")
exporter.add_metric_with_comparison(metric_name, value, model_name, unit="%")  # ⭐ NOUVEAU V5
exporter.add_metrics_dict(metrics_dict)

# Figures
exporter.save_figure(fig, filename, title="", description="", dpi=150)
exporter.add_plot(title, fig, description="", filename=None, dpi=150)

# Tableaux & Code
exporter.add_table(title, data, description="")
exporter.add_code(title, code, language="python")

# Alertes
exporter.add_alert(title, level, message)
# level: "info", "warning", "error", "success"

# Comparaisons
exporter.add_comparison(title, models, description="")

# Finalisation
exporter.get_summary()
exporter.print_summary()
```

### ❌ ERREURS FRÉQUENTES

```python
# ❌ MAUVAIS - format_spec n'existe pas
exporter.add_metric("accuracy", 0.95, format_spec=".2f")

# ✅ BON - Formater la valeur avant
exporter.add_metric("accuracy", f"{0.95*100:.2f}", unit="%")

# ✅ MIEUX - Utiliser add_metric_with_comparison
exporter.add_metric_with_comparison(MetricNames.ACCURACY_TEST, 95.0, "RESNET50")
```

```python
# ❌ MAUVAIS - items n'existe pas
exporter.add_comparison("title", items=[...])

# ✅ BON - Utiliser models
exporter.add_comparison("title", models=[...])
```

---

## 💾 Cache Helper

```python
from modules.cache_helper import NotebookCache, save_checkpoint, load_checkpoint

# Initialiser
cache = NotebookCache("03a_ML_Classique")

# Pattern standard
cached = load_checkpoint(cache, "features_extraction")
if cached is not None:
    X_features = cached["X_features"]
    print("✅ Chargé depuis cache")
else:
    # Calcul long
    X_features = extract_features(X_train)
    save_checkpoint(cache, "features_extraction", X_features=X_features)
    print("💾 Sauvegardé dans cache")
```

---

## 🖼️ Sauvegarde History (Training Curves)

**TOUJOURS sauvegarder l'history après entraînement :**

```python
import pickle
from modules.config import Paths

# Après la boucle d'entraînement
history_path = Paths.MODELS / "resnet50_history.pkl"
with open(history_path, "wb") as f:
    pickle.dump(history, f)
print(f"💾 History sauvegardé: {history_path}")
```

---

## 🪟 DataLoader Windows

**TOUJOURS utiliser num_workers=0 sur Windows :**

```python
# ✅ BON
train_loader = DataLoader(
    train_dataset, 
    batch_size=32, 
    shuffle=True, 
    num_workers=0,  # IMPORTANT sur Windows
    pin_memory=True
)
```

---

## 📁 Structure Fichiers V5

```
TFE_V5/
├── modules/
│   ├── __init__.py        # Exports centralisés
│   ├── config.py          # Paths, MetricNames, ExpectedResults
│   ├── export_helper.py   # IncrementalExporter
│   ├── cache_helper.py    # NotebookCache
│   ├── auto_analysis.py   # AutoAnalyzer
│   └── model_helper.py    # save_model, load_model
├── notebooks/
│   ├── 00_Setup.ipynb
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03a_ML_Classique.ipynb
│   ├── 03b_ML_Classique_Masked.ipynb
│   ├── 04_CNN.ipynb
│   └── 05_ResNet50.ipynb
├── outputs/
│   ├── figures/           # Figures par notebook
│   ├── cache/             # Cache des calculs longs
│   ├── results/           # Résultats intermédiaires
│   └── logs/              # Logs
├── docs_auto/             # Documentation auto-générée (JSON + MD)
├── docs/                  # Documentation académique
├── models/                # Modèles entraînés (.pth)
├── app_dashboard.py       # Dashboard Streamlit
├── requirements.txt
└── check_install.py
```

---

## 📊 Epochs Recommandés

| Notebook | Epochs | Temps estimé | Accuracy attendue |
|----------|--------|--------------|-------------------|
| 03 - ML Classique | N/A | 10-15 min | ~65% |
| 04 - CNN Custom | 10-15 | 45-75 min | ~82% |
| 05 - ResNet50 | Phase1: 10, Phase2: 15 | 30-45 min | ~94% |

---

## 🎯 Pattern Standard Notebook V5

```python
# =============================================================================
# CELLULE 1 : IMPORTS
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
# ... autres imports ...

from modules.config import setup_notebook_environment, Paths, CLASSES
from modules.config import MetricNames, ExpectedResults  # ⭐ V5
from modules.export_helper import init_incremental_export
from modules.cache_helper import NotebookCache, save_checkpoint, load_checkpoint
from modules.auto_analysis import AutoAnalyzer

# =============================================================================
# CELLULE 2 : SETUP
# =============================================================================
paths, config, data_available = setup_notebook_environment(notebook_name="05_ResNet50")
exporter = init_incremental_export("05_ResNet50")
cache = NotebookCache("05_ResNet50")
analyzer = AutoAnalyzer(exporter)

# =============================================================================
# CELLULE 3+ : TRAVAIL AVEC CACHE
# =============================================================================
cached = load_checkpoint(cache, "step_name")
if cached is not None:
    data = cached["data"]
else:
    data = long_computation()
    save_checkpoint(cache, "step_name", data=data)

# =============================================================================
# CELLULE FINALE : EXPORT AVEC COMPARAISON
# =============================================================================
exporter.add_metric_with_comparison(
    MetricNames.ACCURACY_TEST,
    test_accuracy * 100,
    "RESNET50"
)

exporter.print_summary()
analyzer.print_summary()
```

---

## ✅ Checklist Avant Modification

- [ ] J'ai lu ce fichier CONVENTIONS.md
- [ ] J'utilise `MetricNames` pour les noms de métriques
- [ ] J'utilise `add_metric_with_comparison()` pour les métriques de performance
- [ ] Je n'invente PAS de nouveaux paramètres
- [ ] J'utilise `num_workers=0` pour DataLoader
- [ ] Je sauvegarde l'history après entraînement
- [ ] J'utilise le cache pour les calculs >5 min

---

## 🚨 Règles Absolues

1. **`config.py` est la source unique de vérité** - Ne jamais dupliquer
2. **Utiliser `MetricNames`** - Pas de noms arbitraires
3. **Utiliser `add_metric_with_comparison()`** - Pour traçabilité attendu/réel
4. **Sauvegarder l'history** - Toujours après entraînement
5. **Utiliser le cache** - Pour tout calcul >5 min
6. **Vulgariser les descriptions** - Pour le dashboard

---

**Version:** 5.0  
**Auteurs:** Benjamin, Payam, Dominique  
**Projet:** TFE - Détection Pathologies Pulmonaires
