"""
================================================================================
PRE-ANALYSE DES ERREURS DE PREDICTION - 3 SCENARIOS
================================================================================
Script à exécuter UNE FOIS après l'entraînement pour pré-calculer :
- Prédictions sur le test set (3 scénarios)
- Indices des erreurs
- Heatmaps Grad-CAM pour les erreurs (3 scénarios)
- Métriques de confiance

Scénarios:
- A: Modèle brut → Images brutes
- B: Modèle masqué → Images masquées  
- C: Modèle masqué → Images brutes

Usage:
    python generate_error_analysis.py

Output:
    outputs/error_analysis.npz
================================================================================
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
from tqdm import tqdm
import json
from skimage.transform import resize
import cv2

# Configuration
MODELS_DIR = Path("models")
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']


# ============================================================================
# ARCHITECTURE (identique aux notebooks)
# ============================================================================

class ResNet50Classifier(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.model = models.resnet50(weights=None)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)
    
    @property
    def layer4(self):
        return self.model.layer4


# ============================================================================
# GRAD-CAM
# ============================================================================

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        self.hooks.append(target_layer.register_forward_hook(self._save_activation))
        self.hooks.append(target_layer.register_full_backward_hook(self._save_gradient))
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, img_tensor, class_idx=None):
        self.model.eval()
        output = self.model(img_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        probs = torch.softmax(output, dim=1)
        confidence = probs[0, class_idx].item()
        
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, class_idx, confidence
    
    def remove_hooks(self):
        for h in self.hooks:
            h.remove()


def prepare_image(img, target_size=224):
    """Prépare une image pour le modèle"""
    img_resized = resize(img, (target_size, target_size), preserve_range=True, anti_aliasing=True)
    img_rgb = np.stack([img_resized, img_resized, img_resized], axis=0)
    return torch.FloatTensor(img_rgb).unsqueeze(0)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print(" GENERATION DE L'ANALYSE DES ERREURS - 3 SCENARIOS")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Charger les modèles
    model_brut_path = MODELS_DIR / "resnet50_best.pth"
    model_masked_path = MODELS_DIR / "resnet50_masked_best.pth"
    
    if not model_brut_path.exists():
        print(f"❌ Modèle brut non trouvé: {model_brut_path}")
        return
    if not model_masked_path.exists():
        print(f"❌ Modèle masqué non trouvé: {model_masked_path}")
        return
    
    # Charger modèle brut
    print(f"\n📥 Chargement modèle brut: {model_brut_path}")
    model_brut = ResNet50Classifier(num_classes=4)
    checkpoint = torch.load(model_brut_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    model_brut.model.load_state_dict(state_dict)
    model_brut.to(device)
    model_brut.eval()
    print("   ✅ Modèle brut chargé")
    
    # Charger modèle masqué
    print(f"\n📥 Chargement modèle masqué: {model_masked_path}")
    model_masked = ResNet50Classifier(num_classes=4)
    checkpoint = torch.load(model_masked_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    model_masked.model.load_state_dict(state_dict)
    model_masked.to(device)
    model_masked.eval()
    print("   ✅ Modèle masqué chargé")
    
    # Charger les données
    data_path = DATA_DIR / "processed" / "dataset_preprocessed.npz"
    if not data_path.exists():
        print(f"❌ Dataset non trouvé: {data_path}")
        return
    
    print(f"\n📥 Chargement des données: {data_path}")
    data = np.load(data_path, allow_pickle=True)
    X_test = data['X_test']
    y_test = data['y_test']
    M_test = data['M_test']  # Masques binaires déjà présents !
    class_names = list(data['class_names'])
    
    print(f"   ✅ {len(X_test)} images de test")
    print(f"   ✅ Masques M_test trouvés")
    
    # =========================================================================
    # Créer les images masquées (simplement X * M)
    # =========================================================================
    print(f"\n🎭 Application des masques...")
    X_test_masked = X_test * M_test
    masks_found = len(X_test)
    print(f"   ✅ {masks_found} masques appliqués")
    
    # =========================================================================
    # Scénario A: Modèle brut → Images brutes
    # =========================================================================
    print(f"\n🔮 Scénario A: Modèle brut → Images brutes")
    pred_A, conf_A, probs_A = [], [], []
    
    with torch.no_grad():
        for i in tqdm(range(len(X_test)), desc="Scénario A"):
            tensor = prepare_image(X_test[i]).to(device)
            output = model_brut(tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred = output.argmax(1).item()
            
            pred_A.append(pred)
            conf_A.append(probs[pred])
            probs_A.append(probs)
    
    pred_A = np.array(pred_A)
    conf_A = np.array(conf_A)
    probs_A = np.array(probs_A)
    
    # =========================================================================
    # Scénario B: Modèle masqué → Images masquées
    # =========================================================================
    print(f"\n🔮 Scénario B: Modèle masqué → Images masquées")
    pred_B, conf_B, probs_B = [], [], []
    
    with torch.no_grad():
        for i in tqdm(range(len(X_test_masked)), desc="Scénario B"):
            tensor = prepare_image(X_test_masked[i]).to(device)
            output = model_masked(tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred = output.argmax(1).item()
            
            pred_B.append(pred)
            conf_B.append(probs[pred])
            probs_B.append(probs)
    
    pred_B = np.array(pred_B)
    conf_B = np.array(conf_B)
    probs_B = np.array(probs_B)
    
    # =========================================================================
    # Scénario C: Modèle masqué → Images brutes
    # =========================================================================
    print(f"\n🔮 Scénario C: Modèle masqué → Images brutes")
    pred_C, conf_C, probs_C = [], [], []
    
    with torch.no_grad():
        for i in tqdm(range(len(X_test)), desc="Scénario C"):
            tensor = prepare_image(X_test[i]).to(device)
            output = model_masked(tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred = output.argmax(1).item()
            
            pred_C.append(pred)
            conf_C.append(probs[pred])
            probs_C.append(probs)
    
    pred_C = np.array(pred_C)
    conf_C = np.array(conf_C)
    probs_C = np.array(probs_C)
    
    # =========================================================================
    # Identifier les erreurs
    # =========================================================================
    errors_A = pred_A != y_test
    errors_B = pred_B != y_test
    errors_C = pred_C != y_test
    
    # Erreurs dans AU MOINS un scénario
    any_error = errors_A | errors_B | errors_C
    error_indices = np.where(any_error)[0]
    
    acc_A = (pred_A == y_test).mean() * 100
    acc_B = (pred_B == y_test).mean() * 100
    acc_C = (pred_C == y_test).mean() * 100
    
    print(f"\n📊 Résultats:")
    print(f"   Scénario A (Brut→Brut):     {acc_A:.2f}% ({errors_A.sum()} erreurs)")
    print(f"   Scénario B (Masqué→Masqué): {acc_B:.2f}% ({errors_B.sum()} erreurs)")
    print(f"   Scénario C (Masqué→Brut):   {acc_C:.2f}% ({errors_C.sum()} erreurs)")
    print(f"   Erreurs totales à analyser: {len(error_indices)}")
    
    # =========================================================================
    # Générer Grad-CAM pour les erreurs - 3 scénarios
    # =========================================================================
    print(f"\n🔬 Génération Grad-CAM pour {len(error_indices)} images (3 scénarios)...")
    
    heatmaps_A = {}
    heatmaps_B = {}
    heatmaps_C = {}
    
    for idx in tqdm(error_indices, desc="Grad-CAM"):
        # Scénario A
        tensor_brut = prepare_image(X_test[idx]).to(device)
        gradcam_A = GradCAM(model_brut, model_brut.layer4[-1])
        hm_A, _, _ = gradcam_A.generate(tensor_brut)
        gradcam_A.remove_hooks()
        heatmaps_A[idx] = (hm_A * 255).astype(np.uint8)
        
        # Scénario B
        tensor_masked = prepare_image(X_test_masked[idx]).to(device)
        gradcam_B = GradCAM(model_masked, model_masked.layer4[-1])
        hm_B, _, _ = gradcam_B.generate(tensor_masked)
        gradcam_B.remove_hooks()
        heatmaps_B[idx] = (hm_B * 255).astype(np.uint8)
        
        # Scénario C
        gradcam_C = GradCAM(model_masked, model_masked.layer4[-1])
        hm_C, _, _ = gradcam_C.generate(tensor_brut)
        gradcam_C.remove_hooks()
        heatmaps_C[idx] = (hm_C * 255).astype(np.uint8)
    
    # Convertir en arrays
    heatmap_indices = np.array(list(heatmaps_A.keys()))
    heatmap_data_A = np.array([heatmaps_A[i] for i in heatmap_indices])
    heatmap_data_B = np.array([heatmaps_B[i] for i in heatmap_indices])
    heatmap_data_C = np.array([heatmaps_C[i] for i in heatmap_indices])
    
    # =========================================================================
    # Sauvegarder (avec images masquées pour le dashboard)
    # =========================================================================
    output_path = OUTPUT_DIR / "error_analysis.npz"
    print(f"\n💾 Sauvegarde: {output_path}")
    
    # Sauvegarder uniquement les images masquées des erreurs pour économiser l'espace
    X_test_masked_errors = X_test_masked[error_indices]
    
    np.savez_compressed(
        output_path,
        # Prédictions scénario A
        predictions=pred_A,
        confidences=conf_A,
        all_probs=probs_A,
        y_test=y_test,
        # Prédictions scénario B
        predictions_B=pred_B,
        confidences_B=conf_B,
        all_probs_B=probs_B,
        # Prédictions scénario C
        predictions_C=pred_C,
        confidences_C=conf_C,
        all_probs_C=probs_C,
        # Indices d'erreurs
        error_indices=error_indices,
        error_indices_A=np.where(errors_A)[0],
        error_indices_B=np.where(errors_B)[0],
        error_indices_C=np.where(errors_C)[0],
        correct_indices=np.where(~errors_A)[0],
        # Heatmaps
        heatmap_indices=heatmap_indices,
        heatmap_data_A=heatmap_data_A,
        heatmap_data_B=heatmap_data_B,
        heatmap_data_C=heatmap_data_C,
        # Images masquées (pour les erreurs uniquement)
        X_test_masked_errors=X_test_masked_errors,
        # Metadata
        class_names=np.array(class_names),
        accuracy_A=acc_A,
        accuracy_B=acc_B,
        accuracy_C=acc_C,
    )
    
    file_size = output_path.stat().st_size / 1024 / 1024
    print(f"   ✅ Fichier créé ({file_size:.1f} MB)")
    
    # Résumé JSON
    summary_path = OUTPUT_DIR / "error_analysis_summary.json"
    summary = {
        "total_images": int(len(y_test)),
        "masks_found": int(masks_found),
        "scenarios": {
            "A_brut_brut": {"accuracy": float(acc_A), "errors": int(errors_A.sum())},
            "B_masked_masked": {"accuracy": float(acc_B), "errors": int(errors_B.sum())},
            "C_masked_brut": {"accuracy": float(acc_C), "errors": int(errors_C.sum())},
        },
        "total_errors_analyzed": int(len(error_indices)),
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"   ✅ Résumé: {summary_path}")
    
    print("\n" + "=" * 60)
    print(" TERMINÉ")
    print("=" * 60)


if __name__ == "__main__":
    main()
