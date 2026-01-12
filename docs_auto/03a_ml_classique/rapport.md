# 03a_ML_Classique

**Date** : 02/12/2025 14:59

---

## Metriques

| Metrique | Valeur | Description |
|----------|--------|-------------|
| Total Images | 21105 | Nombre total d'images dans le dataset |
| Images Train | 14773 | Images pour l'entrainement (70%) |
| Images Test | 3166 | Images pour l'evaluation finale (15%) |
| Dimension Features | 4073 | Taille du vecteur HOG+LBP+Stats |
| RF Temps Entrainement | 9.6s | Duree entrainement Random Forest |
| RF Val Accuracy | 79.34 | Accuracy sur validation set |
| RF Test Accuracy | 79.03 | Accuracy finale sur test set |
| RF Test F1 | 78.41 | F1-score weighted sur test set |
| SVM Temps Entrainement | 1244.7s | Duree entrainement SVM Linear |
| SVM Val Accuracy | 80.67 | Accuracy sur validation set |
| SVM Test Accuracy | 80.95 | Accuracy finale sur test set |
| SVM Test F1 | 80.96 | F1-score weighted sur test set |

## 📝 Détails

### 1.0 Introduction


## Approche ML Classique - Images Brutes

Avant d'utiliser le Deep Learning, nous etablissons une **baseline** avec des algorithmes de Machine Learning traditionnels.

### Objectifs

1. **Extraction de features** manuelles (HOG, LBP, statistiques)
2. **Random Forest** : Modele ensembliste robuste
3. **SVM Linear** : Efficace en haute dimension
4. **Comparaison** : Identifier la meilleure approche classique

### Features Extraites

- **HOG** (Histogram of Oriented Gradients) : Capture les contours et formes
- **LBP** (Local Binary Patterns) : Texture locale
- **Statistiques** : Moyenne, ecart-type, min, max, percentiles


### 9.0 Synthese


## Synthese - ML Classique (Images Brutes)

### Resultats Cles

**Meilleur modele** : **SVM Linear** avec 80.95% d'accuracy.

### Performances

| Modele | Test Accuracy | Test F1-score | Temps |
|--------|---------------|---------------|-------|
| Random Forest | 79.03% | 78.41% | 9.6s |
| SVM Linear | 80.95% | 80.96% | 1244.7s |

### Observations

1. **Features manuelles** : HOG + LBP + stats capturent bien l'information
2. **Performances** : ~80% d'accuracy, baseline honorable
3. **Rapidite** : Entrainement en secondes (vs heures pour DL)

### Prochaines Etapes

1. **03b** : Meme analyse sur images masquees (validation biais)
2. **04** : CNN from scratch
3. **05** : ResNet50 Transfer Learning


## 📊 Figures

### RF Confusion Matrix

Matrice de confusion Random Forest sur images brutes

![RF Confusion Matrix](figures\03a_ml_classique\rf_confusion_matrix.png)

### SVM Confusion Matrix

Matrice de confusion SVM sur images brutes

![SVM Confusion Matrix](figures\03a_ml_classique\svm_confusion_matrix.png)

### Comparaison ML Classique

Performances RF vs SVM sur images brutes

![Comparaison ML Classique](figures\03a_ml_classique\comparaison_modeles.png)

