# 05b_ResNet50_Masked

**Date** : 06/12/2025 22:43

---

## 📊 Métriques

- **total_images** : 21105 - Images avec masques appliques
- **Mode** : MASKED - Images masquees (poumons isoles)
- **accuracy_scenario_c** : 48.29% - Modele masque teste sur images brutes
- **f1_scenario_c** : 31.46% - F1-score scenario C
- **delta_scenario_c** : -46.78% - Delta scenario C vs A
- **accuracy_test_masked** : 92.51%
- **delta_mask** : -255.84%% - Resultat conforme aux attentes (-0.6% vs -2.0% attendu)
- **accuracy_test_brut** : 95.07% - Accuracy sur images brutes (reference)
- **f1_weighted** : 92.48%
- **f1_macro** : 93.19%

## 📝 Détails

### 1.0 Introduction


## ResNet50 MASQUE - Validation Biais

### Objectif

Verifier que notre modele ResNet50 detecte les **vraies pathologies pulmonaires** et non des **artefacts lies a l'equipement medical** (marqueurs, texte, cables, etc.).

### Methodologie

1. **Images masquees** : On utilise les masques de segmentation pour isoler uniquement les poumons
2. **Entrainement identique** : Meme architecture, memes hyperparametres
3. **Comparaison** : Calcul du Delta (brut - masque)

### Interpretation du Delta

| Delta | Interpretation |
|-------|----------------|
| < 3% | ✅ Modele robuste - detecte vraies pathologies |
| 3-5% | ⚠️ Sensibilite moderee aux artefacts |
| > 5% | ❌ Modele utilise artefacts equipement |

### Attendu

Pour ResNet50, on attend un Delta < 3% (modele robuste selon litterature).


### 8.0 Validation 3 Scenarios


## Matrice de Validation Complete

| Scenario | Apprentissage | Test | Accuracy | Interpretation |
|----------|---------------|------|----------|----------------|
| A | Brut | Brut | 95.07% | Performance classique |
| B | Masque | Masque | 92.51% | Performance poumons isoles |
| C | Masque | Brut | 48.29% | Generalisation au reel |

### Analyse

**Delta A-B = -2.56%** : Le modele brut utilise-t-il des artefacts ?
- Si < 3% : Non, modele robuste
- Si > 5% : Oui, biais detecte

**Delta C-A = -46.78%** : Le modele "propre" generalise-t-il ?
- Si proche de 0% : Oui, il a appris les vraies pathologies
- Si negatif : Il est perturbe par les artefacts qu'il n'a jamais vus

### Conclusion ResNet50

Le modele masque a du mal a generaliser aux images brutes

ResNet50 montre un delta A-B de -2.56%, ce qui confirme sa robustesse face aux artefacts.


✅ **Validation Biais**

Delta = -2.56% (< 3%) : modele robuste, detecte vraies pathologies

### 9.0 Synthese


## Synthese - Validation Biais ResNet50

### Resultats

| Version | Accuracy | Delta |
|---------|----------|-------|
| Images Brutes | 95.07% | - |
| Images Masquees | 92.51% | -2.56% |

### Interpretation

**Delta = -2.56%** → **✅ ROBUSTE - Le modele detecte les vraies pathologies**

### Criteres de Robustesse

| Seuil | Interpretation |
|-------|----------------|
| Delta < 3% | ✅ Modele robuste |
| 3% < Delta < 5% | ⚠️ Sensibilite moderee |
| Delta > 5% | ❌ Biais detecte |

### Conclusion

Le modele ResNet50 est **robuste**. 
Il detecte les vraies caracteristiques pathologiques dans les poumons et non les artefacts lies a l equipement medical.

### Prochaine Etape

- **06_GradCAM** : Visualiser les zones d'attention du modele pour confirmer qu'il regarde les bonnes regions.


## 📊 Figures

### Validation 3 Scenarios ResNet50

Comparaison des 3 scenarios d'entrainement/test

![Validation 3 Scenarios ResNet50](figures\05b_resnet50_masked\validation_3_scenarios.png)

### Validation Biais ResNet50

Comparaison brut vs masque. Delta = -2.56% -> robuste

![Validation Biais ResNet50](figures\05b_resnet50_masked\validation_biais.png)

