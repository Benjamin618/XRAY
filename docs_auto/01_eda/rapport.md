# 01_EDA

*Genere le 2025-12-02 08:47*

---

## Metriques

| Metrique | Valeur | Description |
|----------|--------|-------------|
| Total Images | 21111 |  |
| Ratio desequilibre | 7.6000 |  |

## Dataset : COVID-19 Radiography Database

**21,111 radiographies thoraciques** reparties en 4 classes :

- **COVID-19** : Patients atteints du COVID-19
- **Lung Opacity** : Opacites pulmonaires diverses
- **Normal** : Radiographies saines
- **Viral Pneumonia** : Pneumonie virale (non-COVID)

Source: Kaggle - COVID-19 Radiography Database

**[ATTENTION] Desequilibre Notable**

Ratio 7.6:1 - Considerer class_weight='balanced'

**[ATTENTION] Dimensions differentes**

Images: {(299, 299)}, Masques: {(256, 256)}. Redimensionnement necessaire lors du preprocessing.

## Synthese de l'Exploration des Donnees

### Points Cles Identifies

1. **Volume du dataset**
   - Total : **21,111 images**
   - 4 classes de pathologies pulmonaires

2. **Desequilibre des classes**
   - Classe majoritaire : **Normal** (10,191 images, 48.3%)
   - Classe minoritaire : **Viral Pneumonia** (1,338 images, 6.3%)
   - Ratio : **7.6:1**

3. **Dimensions et format**
   - Images en niveaux de gris (PNG)
   - Masques pulmonaires disponibles

---

### Recommandations pour le Preprocessing

1. **Gerer le desequilibre**
   - Utiliser `class_weight='balanced'` dans les modeles
   - Considerer data augmentation pour les classes minoritaires
   - Stratified split pour preserver les proportions

2. **Preprocessing des images**
   - Normalisation : 0-255 vers 0-1
   - Redimensionnement : 299x299 pour transfer learning
   - Data augmentation : rotations, flips, zooms

3. **Split du dataset**
   - Train : 70%
   - Validation : 15%
   - Test : 15%
   - **Stratifie** pour conserver les proportions

---

**Prochaine etape** : Notebook 02 - Preprocessing

## Figures

### Distribution des Classes

Repartition des images par categorie pathologique

![Distribution des Classes](outputs\figures\01_eda\distribution_classes.png)

### Echantillons par Classe

Exemples representatifs de chaque categorie

![Echantillons par Classe](outputs\figures\01_eda\echantillons_classes.png)

### Application des Masques

Comparaison images brutes vs masquees pour isoler les poumons

![Application des Masques](outputs\figures\01_eda\masques_application.png)

### Distribution des Intensites

Histogrammes des niveaux de gris par classe

![Distribution des Intensites](outputs\figures\01_eda\distribution_intensites.png)

---

*TFE V5 - Master AI & Data Science - DataScientest 2024-25*
