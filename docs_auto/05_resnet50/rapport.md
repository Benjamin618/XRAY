# 05_ResNet50

**Date** : 06/12/2025 21:10

---

## 📊 Métriques

- **total_images** : 21105
- **train_images** : 14773
- **test_images** : 3166
- **accuracy_test** : 95.07% - Resultat conforme aux attentes (+1.1% vs 94.0% attendu)
- **f1_macro** : 95.97% - Resultat conforme aux attentes (+3.0% vs 93.0% attendu)
- **f1_weighted** : 95.05%
- **precision_macro** : 95.08%
- **recall_macro** : 95.07%
- **accuracy_val** : 95.17%
- **epochs** : 25

## 📝 Détails

### 1.0 Introduction


## ResNet50 - Transfer Learning

Le **Transfer Learning** permet d'exploiter les features apprises sur ImageNet (14M images) pour notre tache de classification medicale.

### Pourquoi ResNet50 ?

1. **Skip connections** : Resout le probleme de gradient vanishing
2. **Pre-entraine** : Features generiques deja apprises (edges, textures, formes)
3. **Litterature** : Performances prouvees sur X-ray COVID-19 (~94%, Wang et al. 2020)

### Strategie en 2 Phases

**Phase 1 : Feature Extraction**
- Geler ResNet50 (backbone)
- Entrainer seulement le classifier
- Learning rate eleve (1e-3)

**Phase 2 : Fine-tuning**
- Degeler les dernieres couches
- Affiner tout le reseau
- Learning rate reduit (1e-4)

### Objectif

Atteindre **~94%** d'accuracy (valeur attendue selon litterature).


### 9.0 Synthese


## Synthese - ResNet50 (Images Brutes)

### Resultats

| Metrique | Valeur | Attendu | Delta | Statut |
|----------|--------|---------|-------|--------|
| Test Accuracy | 95.07% | 94.0% | +1.07% | conforme aux attentes |
| Validation Accuracy | 95.17% | - | - | - |
| F1-score (macro) | 95.97% | - | - | - |

### Source Reference

Litterature COVID-19 X-Ray: ResNet50 atteint 93-96% (Wang et al., 2020)

### Architecture

- **Backbone** : ResNet50 pre-entraine ImageNet
- **Strategie** : 2 phases (feature extraction puis fine-tuning)
- **Regularisation** : Dropout + Class weights

### Comparaison avec Autres Modeles

| Modele | Test Accuracy |
|--------|---------------|
| Random Forest | ~80% |
| SVM | ~80% |
| CNN Custom | ~82% |
| **ResNet50** | **95.07%** |

ResNet50 apporte une amelioration significative de **+12-14 points** par rapport aux approches classiques.

### Prochaines Etapes

1. **05b_ResNet50_Masked** : Validation biais avec images masquees
2. **06_GradCAM** : Interpretabilite et visualisation des zones d'attention


## 📊 Figures

### Courbes d'Apprentissage ResNet50

Evolution loss/accuracy - Phase 1 (feature extraction) puis Phase 2 (fine-tuning)

![Courbes d'Apprentissage ResNet50](figures\05_resnet50\learning_curves.png)

### ResNet50 Confusion Matrix

Matrice de confusion ResNet50 (accuracy: 95.07%)

![ResNet50 Confusion Matrix](figures\05_resnet50\confusion_matrix.png)

