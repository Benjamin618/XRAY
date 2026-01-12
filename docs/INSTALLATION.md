# Guide d'Installation Detaille

Guide complet pour installer et configurer le projet TFE sur n'importe quel systeme.

---

## Table des Matieres

1. [Prerequis](#prerequis)
2. [Installation Python](#installation-python)
3. [Clonage du Projet](#clonage-du-projet)
4. [Environnement Virtuel](#environnement-virtuel)
5. [Installation des Dependances](#installation-des-dependances)
6. [Telechargement des Donnees](#telechargement-des-donnees)
7. [Configuration GPU](#configuration-gpu)
8. [Verification](#verification)
9. [Problemes Courants](#problemes-courants)

---

## Prerequis

### Materiel

| Composant | Minimum | Recommande |
|-----------|---------|------------|
| CPU | 4 coeurs | 8+ coeurs |
| RAM | 16 GB | 32 GB |
| Stockage | 50 GB libre | SSD 100 GB |
| GPU | - | NVIDIA 6GB+ VRAM |

### Logiciels

- **Python 3.10+** (3.12 recommande)
- **Git** (optionnel, pour clonage)
- **CUDA 11.8+** (si GPU NVIDIA)

---

## Installation Python

### Windows

1. Telecharger depuis [python.org](https://www.python.org/downloads/)
2. Executer l'installeur
3. **IMPORTANT** : Cocher "Add Python to PATH"
4. Verifier :

```bash
python --version
pip --version
```

### Mac

```bash
# Via Homebrew
brew install python@3.12

# Verifier
python3 --version
```

### Linux (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3-pip

# Verifier
python3 --version
```

---

## Clonage du Projet

### Option 1 : Git

```bash
git clone <repo-url>
cd TFE_V5
```

### Option 2 : Telechargement ZIP

1. Telecharger le ZIP depuis GitHub/GitLab
2. Extraire dans un dossier
3. Ouvrir un terminal dans ce dossier

---

## Environnement Virtuel

**IMPORTANT** : Toujours utiliser un environnement virtuel.

### Creer

```bash
# Windows
python -m venv venv

# Mac/Linux
python3 -m venv venv
```

### Activer

```bash
# Windows (cmd)
venv\Scripts\activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Mac/Linux
source venv/bin/activate
```

Vous devez voir `(venv)` au debut de la ligne de commande.

### Desactiver (quand termine)

```bash
deactivate
```

---

## Installation des Dependances

### Installation Standard

```bash
pip install -r requirements.txt
```

**Temps estime** : 5-10 minutes

### Installation avec GPU NVIDIA

```bash
# Desinstaller PyTorch CPU si deja installe
pip uninstall torch torchvision

# Installer PyTorch avec CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Installation Manuelle (si problemes)

```bash
# Core
pip install numpy pandas matplotlib seaborn

# ML
pip install scikit-learn

# Deep Learning (choisir selon votre config)
# GPU NVIDIA :
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# CPU seulement :
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Images
pip install opencv-python Pillow

# Dashboard
pip install streamlit plotly

# Jupyter
pip install jupyter notebook
```

---

## Telechargement des Donnees

Le dataset **COVID-19 Radiography Database** est disponible sur Kaggle.

### Methode 1 : Telechargement Manuel (Recommande)

1. Aller sur [Kaggle Dataset](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
2. Se connecter / Creer un compte
3. Cliquer "Download"
4. Extraire le ZIP dans le dossier `data/`

### Methode 2 : Kaggle CLI

```bash
# Installer Kaggle CLI
pip install kaggle

# Configurer API (voir kaggle.com/account pour le token)
# Placer kaggle.json dans ~/.kaggle/

# Telecharger
kaggle datasets download -d tawsifurrahman/covid19-radiography-database

# Extraire
unzip covid19-radiography-database.zip -d data/
```

### Structure Attendue

```
data/
├── COVID/
│   ├── images/          # ~3,616 images
│   └── masks/           # Masques de segmentation
├── Lung_Opacity/
│   ├── images/          # ~6,012 images
│   └── masks/
├── Normal/
│   └── images/          # ~10,192 images
└── Viral Pneumonia/
    ├── images/          # ~1,345 images
    └── masks/
```

**Total** : ~21,165 radiographies

### Chemin Personnalise

Si vos donnees sont ailleurs, definir la variable d'environnement :

```bash
# Windows (PowerShell)
$env:TFE_DATA_PATH = "D:\Mon\Chemin\data"

# Mac/Linux
export TFE_DATA_PATH="/chemin/vers/data"
```

---

## Configuration GPU

### Verifier CUDA (NVIDIA)

```bash
nvidia-smi
```

Doit afficher les infos de votre GPU et la version CUDA.

### Tester PyTorch avec GPU

```python
import torch
print(f"CUDA disponible : {torch.cuda.is_available()}")
print(f"GPU : {torch.cuda.get_device_name(0)}")
print(f"Version CUDA : {torch.version.cuda}")
```

### Mac Apple Silicon (M1/M2/M3/M4)

PyTorch utilise automatiquement MPS (Metal Performance Shaders) :

```python
import torch
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device : {device}")
```

---

## Verification

### Script Automatique

```bash
python check_install.py
```

Ce script verifie :
- Version Python
- Imports des bibliotheques
- Disponibilite GPU
- Presence des donnees
- Structure des dossiers

### Verification Manuelle

```python
# Test imports
import numpy as np
import pandas as pd
import torch
import sklearn
import cv2
import streamlit

print("Tous les imports OK!")

# Test GPU
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Mode CPU")
```

### Lancer le Dashboard

```bash
streamlit run app_dashboard.py
```

Doit ouvrir http://localhost:8501

---

## Problemes Courants

### "No module named 'torch'"

```bash
pip install torch torchvision
```

### "CUDA out of memory"

Solutions :
1. Reduire `batch_size` dans les notebooks (16 au lieu de 32)
2. Fermer les autres applications
3. Utiliser un GPU avec plus de VRAM

### Windows : "num_workers" erreur

Dans les DataLoaders, utiliser :

```python
DataLoader(dataset, batch_size=32, num_workers=0)
```

### "Module config not found"

Vous n'etes pas dans le bon repertoire. Lancer depuis la racine du projet.

### "Dataset not found"

1. Verifier que les donnees sont dans `data/`
2. Ou definir `TFE_DATA_PATH`

### Streamlit : "Address already in use"

```bash
# Trouver et tuer le processus
# Windows
netstat -ano | findstr :8501
taskkill /PID <numero> /F

# Mac/Linux
lsof -i :8501
kill -9 <PID>
```

---

## Checklist Installation

- [ ] Python 3.10+ installe
- [ ] Environnement virtuel cree et active
- [ ] Dependances installees (`pip install -r requirements.txt`)
- [ ] Donnees telechargees dans `data/`
- [ ] `python check_install.py` reussi
- [ ] GPU detecte (si applicable)
- [ ] Dashboard Streamlit fonctionne

**Si tous les points sont coches, vous etes pret !**

---

## Support

En cas de probleme :

1. Verifier cette documentation
2. Consulter les Issues du projet
3. Contacter l'equipe via DataScientest

---

**Derniere mise a jour** : Decembre 2024
**Version** : 5.0
