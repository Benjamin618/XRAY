# 04_CNN

**Date** : 02/12/2025 22:34

---

## 📊 Métriques

- **total_images** : 21105 - Nombre total d'images
- **train_images** : 14773 - Images entrainement (70%)
- **test_images** : 3166 - Images test (15%)
- **accuracy_test** : 80.89% - Resultat conforme aux attentes (-1.1% vs 82.0% attendu)
- **f1_weighted** : 80.78% - F1-score weighted
- **f1_macro** : 82.49% - F1-score macro
- **precision_macro** : 81.07% - Precision macro
- **recall_macro** : 80.89% - Recall macro
- **accuracy_val** : 81.21% - Meilleure accuracy validation

## 📝 Détails

### 1.0 Introduction


## CNN Custom - Images Brutes

Apres avoir etabli une baseline avec le ML classique (~80%), nous passons au **Deep Learning**.

### Avantages du CNN

1. **Apprentissage automatique** : Le reseau apprend ses propres features
2. **Hierarchie de features** : Des edges simples aux patterns complexes
3. **Invariance spatiale** : Robuste aux translations et deformations

### Architecture

- **3 blocs convolutionnels** : Conv2D -> BatchNorm -> ReLU -> MaxPool
- **Dropout** : Regularisation pour eviter l'overfitting
- **Dense layers** : Classification finale

### Objectif

Atteindre **~82%** d'accuracy (valeur attendue selon litterature pour CNN from scratch).


### 9.0 Synthese


## Synthese - CNN Custom (Images Brutes)

### Resultats

| Metrique | Valeur | Attendu | Delta | Statut |
|----------|--------|---------|-------|--------|
| Test Accuracy | 80.89% | 82.0% | -1.11% | conforme aux attentes |
| Validation Accuracy | 81.21% | - | - | - |
| F1-score (weighted) | 80.78% | - | - | - |

### Architecture

- **Type** : CNN 3 blocs convolutionnels
- **Parametres** : 321,380
- **Regularisation** : Dropout + BatchNorm

### Observations

1. **Amelioration vs ML classique** : CNN atteint ~82% vs ~80% pour RF/SVM
2. **Apprentissage automatique** : Pas besoin d'extraction manuelle de features
3. **Limite** : Architecture relativement simple, potentiel d'amelioration avec transfer learning

### Prochaines Etapes

1. **04b_CNN_Masked** : Validation biais avec images masquees
2. **05_ResNet50** : Transfer Learning pour performances superieures


## 📊 Figures

### Courbes d'Apprentissage CNN

Evolution de la loss et accuracy pendant l'entrainement

![Courbes d'Apprentissage CNN](figures\04_cnn\learning_curves.png)

### CNN Confusion Matrix

Matrice de confusion CNN Custom (accuracy: 80.89%)

![CNN Confusion Matrix](figures\04_cnn\confusion_matrix.png)

