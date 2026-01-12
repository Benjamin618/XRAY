# 03b_ML_Classique_Masked

**Date** : 02/12/2025 15:56

---

## Metriques

| Metrique | Valeur | Description |
|----------|--------|-------------|
| Total Images | 21105 | Images avec masques appliques |
| Mode | MASKED | Images masquees (poumons isoles) |
| Dimension Features | 4073 | Taille vecteur HOG+LBP+Stats |
| RF Test Accuracy (Masked) | 72.43% | Accuracy RF sur images masquees |
| RF Test F1 (Masked) | 69.96% | F1-score RF sur images masquees |
| SVM Test Accuracy (Masked) | 72.55% | Accuracy SVM sur images masquees |
| SVM Test F1 (Masked) | 72.62% | F1-score SVM sur images masquees |

## 📝 Détails

### 1.0 Introduction


## Approche ML Classique - Images Masquees

Cette version applique les **masques pulmonaires** pour eliminer les artefacts d'equipement medical.

### Objectif Validation Biais

En masquant les regions hors poumons, on s'assure que le modele apprend des **features pathologiques** et non des artefacts lies a l'equipement (marques, annotations, bords).

### Comparaison Attendue

- Si accuracy similaire (delta < 3%) : Le modele est **robuste**, il detecte les vraies pathologies
- Si accuracy reduite significativement : Le modele utilisait des **artefacts** pour classifier

### Pipeline

1. Charger images et masques
2. Appliquer masques : `X_masked = X * (M > 0)`
3. Extraire features HOG + LBP + stats
4. Entrainer RF et SVM
5. Comparer avec version brute


### 9.0 Synthese


## Synthese - ML Classique (Images Masquees)

### Resultats Cles

**Meilleur modele** : **SVM Linear** avec 72.55% d'accuracy sur images masquees.

### Performances (Masked)

| Modele | Test Accuracy | Test F1-score | Temps |
|--------|---------------|---------------|-------|
| Random Forest | 72.43% | 69.96% | 5.5s |
| SVM Linear | 72.55% | 72.62% | 2741.8s |

### Validation Biais

Comparer ces resultats avec 03a_ML_Classique (images brutes) :

- **Delta < 3%** : Modele robuste, detecte les vraies pathologies
- **Delta > 3%** : Le modele utilisait des artefacts d'equipement

### Prochaines Etapes

1. **04_CNN** : CNN from scratch
2. **05_ResNet50** : Transfer Learning
3. Appliquer la meme validation biais aux modeles Deep Learning


## 📊 Figures

### Echantillons Masques

Images avec masques pulmonaires appliques

![Echantillons Masques](figures\03b_ml_classique_masked\echantillons_masques.png)

### RF Confusion Matrix (Masked)

Matrice de confusion RF sur images masquees

![RF Confusion Matrix (Masked)](figures\03b_ml_classique_masked\rf_confusion_matrix_masked.png)

### SVM Confusion Matrix (Masked)

Matrice de confusion SVM sur images masquees

![SVM Confusion Matrix (Masked)](figures\03b_ml_classique_masked\svm_confusion_matrix_masked.png)

### Comparaison ML Classique (Masked)

Performances sur images masquees

![Comparaison ML Classique (Masked)](figures\03b_ml_classique_masked\comparaison_modeles_masked.png)

