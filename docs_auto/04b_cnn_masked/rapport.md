# 04b_CNN_Masked

**Date** : 03/12/2025 17:10

---

## 📊 Métriques

- **accuracy_test_masked** : 67.59%
- **delta_mask** : -1329.75%% - Resultat inferieur aux attentes (-11.3% vs -2.0% attendu)
- **accuracy_test_brut** : 80.89%
- **f1_weighted** : 68.79%
- **accuracy_scenario_c** : 23.63% - Scenario C: Modele masque teste sur images brutes

## 📝 Détails

### 1.0 Introduction


## CNN Custom MASQUE - Validation Biais

Verification que le CNN custom detecte les vraies pathologies et non les artefacts.

### Methodologie
- Images masquees (poumons isoles)
- Architecture identique a 04_CNN
- Comparaison Delta brut vs masque


❌ **Validation Biais CNN**

Delta = -13.30% -> biaise

### 8.0 Validation 3 Scenarios


## Matrice de Validation Complete

| Scenario | Apprentissage | Test | Accuracy | Delta vs A |
|----------|---------------|------|----------|------------|
| A | Brut | Brut | 80.89% | - |
| B | Masque | Masque | 67.59% | -13.30% |
| C | Masque | Brut | 23.63% | -57.26% |

### Interpretation

**Delta B-A = -13.30%** : BIAIS DETECTE - le modele utilisait des artefacts

**Scenario C = 23.63%** : Le modele propre est completement perturbe par les artefacts (quasi-hasard)


### 9.0 Synthese


## Synthese - Validation Biais CNN Custom

### Resultats Cles

- **Scenario A** (reference): 80.89%
- **Scenario B** (poumons isoles): 67.59% (delta -13.30%)
- **Scenario C** (generalisation): 23.63% (delta -57.26%)

### Verdict

BIAIS DETECTE - le modele utilisait des artefacts

### Conclusion

Le CNN Custom montre un biais significatif. Le scenario C (23.63%) proche du hasard (25%) 
confirme que le modele entraine proprement ne peut pas generaliser aux images brutes car 
les artefacts qu'il n'a jamais vus perturbent completement sa prediction.


## 📊 Figures

### Validation Biais CNN

Delta = -13.30%

![Validation Biais CNN](figures\04b_cnn_masked\validation_biais.png)

### Validation 3 Scenarios CNN

Comparaison A (brut), B (masque), C (generalisation)

![Validation 3 Scenarios CNN](figures\04b_cnn_masked\validation_3_scenarios.png)

