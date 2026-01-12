# Rapport

**Notebook:** 02_Preprocessing

*Genere le 2025-12-02 13:16*

---

## Metriques

| Metrique | Valeur | Description |
|----------|--------|-------------|
| Paires Images-Masques | 21105 | Nombre de paires image/masque validees |
| COVID - Images sans masque | 6 | Images COVID exclues (pas de masque) |
| Images Traitees | 21105 | Nombre d'images apres preprocessing |
| Split Train | 14,773 |  |
| Split Val | 3,166 |  |
| Split Test | 3,166 |  |
| Fichier | 1551.0 MB | Taille du fichier preprocessed |

**[ATTENTION] Images sans masque**

6 images exclues car sans masque correspondant. Appariement par nom de fichier utilise pour garantir coherence.

## Verification Appariement Images/Masques

### Methode

Chaque image est appariee a son masque par **nom de fichier identique**.
Cette methode garantit que l'image `COVID-123.png` est associee au masque `COVID-123.png`.

### Resultats

| Classe | Images | Masques | Paires Valides | Exclues |
|--------|--------|---------|----------------|----------|
| COVID | 3570 | 3564 | 3564 | 6 |
| Lung_Opacity | 6012 | 6012 | 6012 | 0 |
| Normal | 10191 | 10191 | 10191 | 0 |
| Viral Pneumonia | 1338 | 1338 | 1338 | 0 |

**Total paires valides** : 21105

### Importance

Un mauvais appariement causerait des masques appliques sur les mauvaises images,
rendant la validation biais completement invalide.

## Dimensions Initiales

- Images : 299 x 299
- Masques : 256 x 256
- Cible : 299 x 299

Action : Redimensionnement des masques necessaire (INTER_NEAREST pour preserver binarite)

**[ATTENTION] Dimensions differentes**

Images (299, 299) vs Masques (256, 256) - Redimensionnement INTER_NEAREST

**[ATTENTION] Desequilibre Notable**

Ratio 7.6:1 - Considerer class_weight='balanced'

## Synthese du Preprocessing

### Appariement Images-Masques (CRITIQUE)

- **Methode** : Matching par nom de fichier identique
- **Paires valides** : 21,105
- **Images exclues** : 6 (sans masque correspondant)

### Transformations Appliquees

1. **Uniformisation** : Toutes les images en 2D (299x299)
2. **Normalisation** : Valeurs 0-255 vers 0-1
3. **Binarisation** : Masques convertis en 0 ou 1
4. **Split stratifie** : 14,773 / 3,166 / 3,166
5. **Class weights** : Calcules pour equilibrer l'entrainement

### Donnees Sauvegardees

**Fichier** : `data/processed/dataset_preprocessed.npz` (1551.0 MB)

**Contenu** :
- X_train, X_val, X_test : Images normalisees
- M_train, M_val, M_test : Masques binarises
- y_train, y_val, y_test : Labels
- class_names : Noms des classes
- class_weights : Poids pour l'entrainement

### Prochaine Etape

Notebook 03a : Machine Learning Classique (Random Forest, SVM) - Images Brutes
Notebook 03b : Machine Learning Classique - Images Masquees (Validation Biais)

## Figures

### Verification Appariement

Verification visuelle que chaque masque correspond a son image

![Verification Appariement](outputs\figures\02_preprocessing\verification_appariement.png)

### Class Weights

Poids pour compenser le desequilibre des classes

![Class Weights](outputs\figures\02_preprocessing\class_weights.png)

---

*TFE V5 - Master AI & Data Science - DataScientest 2024-25*
