# Conventions du Projet TFE V5

**LIRE CE FICHIER AVANT TOUTE MODIFICATION**

---

## Structure des Notebooks

### Nommage

```
00_Setup.ipynb
01_EDA.ipynb
02_Preprocessing.ipynb
03_ML_Classique.ipynb
03_ML_Classique_MASKED.ipynb
04_CNN_Custom.ipynb
05_ResNet50.ipynb
05_ResNet50_MASKED.ipynb
06_GradCAM_Interpretabilite.ipynb
```

- Prefixe numerique pour l'ordre d'execution
- Suffixe `_MASKED` pour les versions avec masques

### Cellule 1 : Imports

```python
# Imports standard
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

# TFE modules
import sys
sys.path.append('..')
from modules.config import setup_notebook_environment, Paths
from modules.export_helper import init_incremental_export
from modules.cache_helper import NotebookCache
```

### Cellule 2 : Setup

```python
# Configuration
paths, config, data_available = setup_notebook_environment(
    notebook_name="XX - Nom du Notebook"
)

# Exporter
exporter = init_incremental_export("XX - Nom du Notebook")

# Cache
cache = NotebookCache("xx_nom_notebook")
```

---

## Nommage des Variables

### Donnees

```python
# Images et labels
X_train, X_val, X_test    # Features
y_train, y_val, y_test    # Labels

# DataLoaders
train_loader, val_loader, test_loader
```

### Modeles

```python
model                      # Modele principal
best_model_path           # Chemin sauvegarde
```

### Metriques

```python
train_loss, val_loss, test_loss
train_acc, val_acc, test_acc
train_f1, val_f1, test_f1
```

### History

```python
history = {
    'train_loss': [],
    'val_loss': [],
    'train_acc': [],
    'val_acc': []
}
```

### Boucles

```python
for epoch in range(num_epochs):
    for batch_idx, (images, labels) in enumerate(loader):
        # Utiliser batch_idx, pas i ou idx
```

---

## DataLoader Windows

**TOUJOURS utiliser num_workers=0 sur Windows :**

```python
# BON
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,      # IMPORTANT sur Windows
    pin_memory=True
)

# MAUVAIS - plante sur Windows
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    num_workers=4       # RuntimeError
)
```

---

## Sauvegarde History

**TOUJOURS sauvegarder l'history apres entrainement :**

```python
import pickle

# Apres la boucle d'entrainement
history_path = Paths.MODELS / "model_history.pkl"
with open(history_path, "wb") as f:
    pickle.dump(history, f)
print(f"History sauvegarde: {history_path}")
```

---

## Cache pour Calculs Longs

**Pour tout calcul > 5 minutes :**

```python
from modules.cache_helper import save_checkpoint, load_checkpoint

# Charger depuis cache si disponible
cached = load_checkpoint(cache, "step_name")
if cached:
    X_train = cached["X_train"]
    y_train = cached["y_train"]
    print("Charge depuis cache")
else:
    # Calcul long
    X_train, y_train = long_computation()
    
    # Sauvegarder
    save_checkpoint(cache, "step_name", X_train=X_train, y_train=y_train)
```

---

## Export Documentation

### Sections

```python
exporter.add_section("1.0 Introduction", """
## Titre

Description du contenu...
""")
```

### Metriques

```python
exporter.add_metric(
    "Accuracy",
    f"{accuracy*100:.2f}",
    unit="%",
    description="Description claire et vulgarisee"
)
```

### Figures

```python
exporter.save_figure(
    fig,
    "nom_figure.png",
    title="Titre de la figure",
    description="Ce que montre cette figure"
)
```

### Alertes

```python
exporter.add_alert(
    "Desequilibre detecte",
    "warning",
    "Message explicatif"
)
# Niveaux: info, warning, error, success
```

---

## Epochs Recommandes

| Notebook | Epochs | Temps GPU | Accuracy attendue |
|----------|--------|-----------|-------------------|
| 03 - ML Classique | N/A | 10-15 min | ~80% |
| 04 - CNN Custom | 10 | 45-75 min | ~85% |
| 05 - ResNet50 | Phase1: 10, Phase2: 20 | 30-45 min | ~95% |

---

## Checklist Avant Commit

### Code

- [ ] Aucun chemin absolu (utiliser Paths)
- [ ] num_workers=0 pour DataLoader
- [ ] History sauvegarde apres entrainement
- [ ] Cache pour calculs longs
- [ ] Variables nommees correctement

### Documentation

- [ ] Chaque cellule a un titre markdown
- [ ] Code commente (pourquoi, pas juste quoi)
- [ ] Descriptions vulgarisees pour l'export

### Notebook

- [ ] Outputs nettoyes avant commit
- [ ] Fonctionne en Run All
- [ ] Temps d'execution raisonnable

---

## Erreurs a Eviter

### 1. Chemins absolus

```python
# MAUVAIS
data_path = "D:/MonChemin/data"

# BON
data_path = Paths.DATA_ROOT
```

### 2. Oublier le seed

```python
# BON - au debut du notebook
np.random.seed(42)
torch.manual_seed(42)
```

### 3. GPU mal gere

```python
# BON
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
images = images.to(device)
```

---

## Contact

Questions sur les conventions : contacter l'equipe via DataScientest.

---

**Derniere mise a jour** : Decembre 2024
**Version** : 5.0
