# 📚 API COMPLÈTE - TFE Modules V5

**Version:** 5.0  
**Dernière mise à jour:** 02/12/2025

---

## 🔧 config.py

### Fonction `setup_notebook_environment()`

```python
from modules.config import setup_notebook_environment

paths, config, data_available = setup_notebook_environment(
    seed=42, 
    notebook_name="01_EDA"
)
```

**Retourne:**
- `paths`: Instance de la classe `Paths`
- `config`: Dict avec `device`, `output_dir`, `figures_dir`, `gpu_name`, `gpu_memory`
- `data_available`: Bool - True si les données sont accessibles

---

### Classe `Paths`

**Attributs de chemins:**

```python
from modules.config import Paths

Paths.ROOT              # Racine du projet (auto-détectée)
Paths.DATA_ROOT         # Racine des données
Paths.MODULES           # modules/
Paths.NOTEBOOKS         # notebooks/
Paths.MODELS            # models/
Paths.OUTPUTS           # outputs/
Paths.FIGURES           # outputs/figures/
Paths.RESULTS           # outputs/results/
Paths.LOGS              # outputs/logs/
Paths.CACHE             # outputs/cache/
Paths.DOCS              # docs/
Paths.DOCS_AUTO         # docs_auto/
```

**Méthodes:**

```python
Paths.create_all()                              # Crée tous les dossiers
Paths.get_notebook_output_dir(name)             # outputs/results/nom_normalise/
Paths.get_notebook_figures_dir(name)            # outputs/figures/nom_normalise/
Paths.get_all_images(class_name)                # Liste images d'une classe
Paths.get_all_masks(class_name)                 # Liste masques d'une classe
```

---

### Classe `MetricNames` ⭐ NOUVEAU V5

**Noms standardisés pour toutes les métriques:**

```python
from modules.config import MetricNames

# Comptages
MetricNames.TOTAL_IMAGES        # "total_images"
MetricNames.TRAIN_IMAGES        # "train_images"
MetricNames.VAL_IMAGES          # "val_images"
MetricNames.TEST_IMAGES         # "test_images"

# Performance
MetricNames.ACCURACY_TRAIN      # "accuracy_train"
MetricNames.ACCURACY_VAL        # "accuracy_val"
MetricNames.ACCURACY_TEST       # "accuracy_test"
MetricNames.F1_MACRO            # "f1_macro"
MetricNames.F1_WEIGHTED         # "f1_weighted"
MetricNames.PRECISION_MACRO     # "precision_macro"
MetricNames.RECALL_MACRO        # "recall_macro"

# Validation biais
MetricNames.ACCURACY_TEST_MASKED  # "accuracy_test_masked"
MetricNames.DELTA_MASK            # "delta_mask"

# Entraînement
MetricNames.TRAIN_TIME          # "train_time_seconds"
MetricNames.EPOCHS              # "epochs"
MetricNames.BEST_EPOCH          # "best_epoch"
```

---

### Classe `ExpectedResults` ⭐ NOUVEAU V5

**Valeurs attendues basées sur la littérature:**

```python
from modules.config import ExpectedResults, MetricNames

# Accéder aux valeurs attendues
expected = ExpectedResults.RESNET50[MetricNames.ACCURACY_TEST]
# {'expected': 94.0, 'tolerance': 3.0, 'source': 'Litterature COVID-19...'}

# Comparer avec valeur réelle
comparison = ExpectedResults.compare("RESNET50", MetricNames.ACCURACY_TEST, 94.79)
# {'expected': 94.0, 'actual': 94.79, 'delta': 0.79, 'status': 'success', ...}

# Générer commentaire automatique
comment = ExpectedResults.generate_comment("RESNET50", MetricNames.ACCURACY_TEST, 94.79)
# "Resultat conforme aux attentes (+0.8% vs 94.0% attendu)"
```

**Modèles disponibles:**

| Modèle | Accuracy attendue | Source |
|--------|-------------------|--------|
| `RANDOM_FOREST` | ~65% ±8% | Baseline ML sur features HOG/LBP |
| `SVM` | ~68% ±8% | SVM linéaire sur HOG |
| `CNN_CUSTOM` | ~82% ±5% | CNN sans pré-entraînement |
| `RESNET50` | ~94% ±3% | Wang et al., 2020 |

Versions masquées: `RANDOM_FOREST_MASKED`, `SVM_MASKED`, `CNN_CUSTOM_MASKED`, `RESNET50_MASKED`

---

## 📤 export_helper.py

### Fonction `init_incremental_export()`

```python
from modules.export_helper import init_incremental_export

exporter = init_incremental_export("01_EDA")
```

---

### Classe `IncrementalExporter`

**Texte & Sections:**

```python
exporter.add_section(title, content)         # Ajoute section texte
exporter.add_text(title, content)            # Alias de add_section
```

**Métriques:**

```python
# Standard
exporter.add_metric(name, value, unit="", description="")
exporter.add_metrics_dict(metrics_dict)

# ⭐ NOUVEAU V5 - Avec comparaison automatique
exporter.add_metric_with_comparison(
    metric_name,      # Utiliser MetricNames.XXX
    value,            # Valeur réelle
    model_name,       # "RESNET50", "RANDOM_FOREST", etc.
    unit="%",         # Unité (défaut: %)
    custom_comment="" # Commentaire personnalisé (optionnel)
)
```

**Figures:**

```python
exporter.save_figure(fig, filename, title="", description="", dpi=150)
exporter.add_plot(title, fig, description="", filename=None, dpi=150)
```

**Autres:**

```python
exporter.add_table(title, data, description="")
exporter.add_code(title, code, language="python")
exporter.add_alert(title, level, message)    # level: info/warning/error/success
exporter.add_comparison(title, models, description="")
```

**Finalisation:**

```python
summary = exporter.get_summary()
exporter.print_summary()
```

---

## 💾 cache_helper.py

### Classe `NotebookCache`

```python
from modules.cache_helper import NotebookCache, save_checkpoint, load_checkpoint

cache = NotebookCache("03a_ML_Classique")

# Vérifier si cache existe
if cache.exists("step_id"):
    print("Cache disponible")

# Charger
cached = load_checkpoint(cache, "step_id")
if cached is not None:
    X = cached["X"]

# Sauvegarder
save_checkpoint(cache, "step_id", X=X, y=y, scaler=scaler)

# Nettoyer
cache.clear("step_id")           # Un step
cache.clear_all()                # Tout le notebook
```

**Fonctions globales:**

```python
from modules.cache_helper import clean_all_caches

clean_all_caches(confirm=True)   # Nettoie TOUT le cache
```

---

## 🔍 auto_analysis.py

### Classe `AutoAnalyzer`

```python
from modules.auto_analysis import AutoAnalyzer

analyzer = AutoAnalyzer(exporter)

# Analyses automatiques
analyzer.analyze_class_distribution(class_counts)
analyzer.analyze_dimensions(unique_dims)
analyzer.analyze_metrics(metrics_dict)

# Affichage
analyzer.print_summary()
alerts = analyzer.get_alerts()
```

---

## 🤖 model_helper.py

### Sauvegarde de modèle

```python
from modules.model_helper import save_model

save_model(
    model,
    filename="resnet50_best.pth",
    metrics={'accuracy': 0.947, 'f1_macro': 0.945},
    classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia'],
    history=history,
    extra_info={'epochs': 25, 'batch_size': 32}
)
```

### Chargement de modèle

```python
from modules.model_helper import load_model

model, checkpoint = load_model(model_instance, "resnet50_best.pth")
# checkpoint contient: metrics, classes, history, saved_at, etc.
```

### Autres fonctions

```python
from modules.model_helper import find_best_model, list_models, get_model_metrics

best_path = find_best_model("*best*.pth")
models = list_models()
metrics = get_model_metrics("resnet50_best.pth")
```

---

## 📊 Exemples Complets

### Setup Initial V5

```python
from modules.config import setup_notebook_environment, Paths, CLASSES
from modules.config import MetricNames, ExpectedResults
from modules.export_helper import init_incremental_export
from modules.cache_helper import NotebookCache, save_checkpoint, load_checkpoint
from modules.auto_analysis import AutoAnalyzer

# Setup
paths, config, data_available = setup_notebook_environment(
    notebook_name="05_ResNet50"
)

# Export
exporter = init_incremental_export("05_ResNet50")

# Cache
cache = NotebookCache("05_ResNet50")

# Analyzer
analyzer = AutoAnalyzer(exporter)
```

### Export Métrique avec Comparaison

```python
# Après évaluation du modèle
test_accuracy = evaluate_model(model, test_loader)

# ✅ BON - Export avec comparaison automatique
exporter.add_metric_with_comparison(
    MetricNames.ACCURACY_TEST,
    test_accuracy * 100,  # En pourcentage
    "RESNET50"
)
# Sortie: ✅ accuracy_test: 94.79% (attendu: 94.0%, delta: +0.79%)
```

### Pattern Cache Complet

```python
step_id = "features_extraction"
cached = load_checkpoint(cache, step_id)

if cached is not None:
    X_train_feat = cached['X_train_feat']
    X_val_feat = cached['X_val_feat']
    scaler = cached['scaler']
    print(f"✅ Chargé depuis cache")
else:
    print(f"⚙️ Extraction des features...")
    X_train_feat = extract_features(X_train)
    X_val_feat = extract_features(X_val)
    
    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(X_train_feat)
    X_val_feat = scaler.transform(X_val_feat)
    
    save_checkpoint(cache, step_id,
                   X_train_feat=X_train_feat,
                   X_val_feat=X_val_feat,
                   scaler=scaler)
    print(f"💾 Sauvegardé dans cache")
```

### Sauvegarde Modèle avec Métadonnées

```python
from modules.model_helper import save_model
from modules.config import CLASSES

save_model(
    model,
    filename="resnet50_brut_best.pth",
    metrics={
        'accuracy': test_acc,
        'f1_macro': test_f1,
        'precision': test_precision,
        'recall': test_recall
    },
    classes=CLASSES,
    history=history,
    extra_info={
        'epochs': num_epochs,
        'batch_size': batch_size,
        'learning_rate': lr,
        'masked': False
    }
)
```

### Finalisation Notebook

```python
# Résumé des exports
exporter.print_summary()

# Résumé des alertes
analyzer.print_summary()

print("\n" + "="*60)
print(" NOTEBOOK TERMINÉ")
print("="*60)
print(f"Documentation: {Paths.DOCS_AUTO}/05_resnet50/")
print(f"Figures: {Paths.FIGURES}/05_resnet50/")
```

---

## 🎯 Niveaux d'Alerte

| Niveau | Icône | Usage |
|--------|-------|-------|
| `"info"` | ℹ️ | Information neutre |
| `"warning"` | ⚠️ | Attention requise |
| `"error"` | ❌ | Problème critique |
| `"success"` | ✅ | Validation OK |

---

## ✅ Toutes les Méthodes Disponibles

### config.py (13 exports)
- `setup_notebook_environment()`
- `Paths` (classe)
- `MetricNames` (classe) ⭐
- `ExpectedResults` (classe) ⭐
- `get_device()`
- `get_gpu_info()`
- `print_gpu_memory()`
- `get_class_distribution()`
- `print_class_distribution()`
- `CLASSES`, `CLASS_FOLDERS`, `NUM_CLASSES`
- `IMAGE_SIZE`, `IMAGE_CHANNELS`
- `DEFAULT_BATCH_SIZE`, `DEFAULT_LEARNING_RATE`, `DEFAULT_EPOCHS`

### export_helper.py (12 méthodes)
- `init_incremental_export()`
- `add_section()` / `add_text()`
- `add_metric()`
- `add_metric_with_comparison()` ⭐
- `add_metrics_dict()`
- `save_figure()` / `add_plot()`
- `add_table()`
- `add_code()`
- `add_alert()`
- `add_comparison()`
- `get_summary()` / `print_summary()`

### cache_helper.py (5 exports)
- `NotebookCache` (classe)
- `save_checkpoint()`
- `load_checkpoint()`
- `clean_all_caches()`

### auto_analysis.py (3 exports)
- `AutoAnalyzer` (classe)
- `AlertLevel` (enum)
- `Alert` (dataclass)

### model_helper.py (5 exports)
- `save_model()`
- `load_model()`
- `find_best_model()`
- `list_models()`
- `get_model_metrics()`

**TOTAL: 38 exports disponibles** 🎉

---

**Version:** 5.0  
**Auteurs:** Benjamin, Payam, Dominique  
**Projet:** TFE - Détection Pathologies Pulmonaires
