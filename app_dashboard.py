"""
================================================================================
TFE Dashboard V5 - Detection de Pathologies Pulmonaires
================================================================================
Dashboard Streamlit unifie pour le projet TFE
Auteurs: Benjamin, Payam, Dominique
Master AI & Data Science - DataScientest 2024-25
================================================================================
"""

import streamlit as st
from pathlib import Path
import re
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt

# Deep Learning imports (optionnels pour Grad-CAM)
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms, models
    from PIL import Image
    import cv2
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ============================================================================
# IMPORT CONFIGURATION CENTRALISEE
# ============================================================================
# Le dashboard utilise modules/config.py comme source unique de configuration.
# Cela garantit la coherence des chemins entre notebooks et dashboard.

try:
    from modules.config import (
        Paths,
        CLASSES,
        ExpectedResults, 
        MetricNames,
        find_project_root,
        find_data_root,
    )
    CONFIG_AVAILABLE = True

    # print(find_data_root())
       
    class Config:
        """
        Configuration du dashboard basee sur modules/config.py
        
        Cette classe herite des chemins definis dans Paths pour garantir
        la coherence avec les notebooks.
        """
        # Chemins depuis modules/config.py
        BASE_DIR = Paths.ROOT
        DATA_DIR = Paths.DATA_ROOT
        MODELS_DIR = Paths.MODELS
        DOCS_DIR = Paths.DOCS
        DOCS_AUTO_DIR = Paths.DOCS_AUTO
        OUTPUTS_DIR = Paths.OUTPUTS
        PROCESSED_DIR = Paths.PROCESSED
        DATASET_FILE = Paths.DATASET_FILE
        AUGMENTED_DATASET_FILE = Paths.AUGMENTED_DATASET_FILE
        
        # Classes depuis modules/config.py
        CLASSES = CLASSES
        CLASS_FOLDERS = Paths.CLASS_FOLDERS
        
        # Resultats de reference (fallback si docs_auto non disponible)
        REFERENCE_RESULTS = {
            'Random Forest': {'accuracy': 79.97, 'masked': 72.90, 'delta': -7.07},
            'SVM': {'accuracy': 80.48, 'masked': 71.86, 'delta': -8.62},
            'CNN Custom': {'accuracy': 81.10, 'masked': None, 'delta': None},
            'ResNet50': {'accuracy': 94.79, 'masked': 92.32, 'delta': -2.47},
        }
        
        # Styles pour affichage
        NOTEBOOK_STYLES = {
            'ml_classique': {'name': 'ML Classique', 'icon': '🌲', 'color': '#2ecc71'},
            'random_forest': {'name': 'Random Forest', 'icon': '🌲', 'color': '#2ecc71'},
            'svm': {'name': 'SVM', 'icon': '📐', 'color': '#3498db'},
            'cnn': {'name': 'CNN', 'icon': '🧠', 'color': '#9b59b6'},
            'resnet': {'name': 'ResNet50', 'icon': '🎯', 'color': '#e74c3c'},
            'transfer': {'name': 'Transfer Learning', 'icon': '🎯', 'color': '#e74c3c'},
            'gradcam': {'name': 'Grad-CAM', 'icon': '🔬', 'color': '#f39c12'},
        }

except ImportError:
    # Fallback si modules/config.py n'est pas accessible
    # (ex: execution standalone sans structure projet complete)
    CONFIG_AVAILABLE = False
    CLASSES = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    
    class Config:
        """Configuration fallback (modules/config.py non disponible)"""
        BASE_DIR = Path(__file__).parent
        DATA_DIR = BASE_DIR / "data"
        MODELS_DIR = BASE_DIR / "models"
        DOCS_DIR = BASE_DIR / "docs"
        DOCS_AUTO_DIR = BASE_DIR / "docs_auto"
        OUTPUTS_DIR = BASE_DIR / "outputs"
        PROCESSED_DIR = BASE_DIR / "data" / "processed"
        DATASET_FILE = PROCESSED_DIR / "dataset_preprocessed.npz"
        AUGMENTED_DATASET_FILE = PROCESSED_DIR / "dataset_augmented.npz"
        
        CLASSES = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
        CLASS_FOLDERS = {
            'COVID': 'COVID',
            'Lung_Opacity': 'Lung_Opacity',
            'Normal': 'Normal',
            'Viral_Pneumonia': 'Viral Pneumonia'
        }
        
        REFERENCE_RESULTS = {
            'Random Forest': {'accuracy': 79.97, 'masked': 72.90, 'delta': -7.07},
            'SVM': {'accuracy': 80.48, 'masked': 71.86, 'delta': -8.62},
            'CNN Custom': {'accuracy': 81.10, 'masked': None, 'delta': None},
            'ResNet50': {'accuracy': 94.79, 'masked': 92.32, 'delta': -2.47},
        }
        
        NOTEBOOK_STYLES = {
            'ml_classique': {'name': 'ML Classique', 'icon': '🌲', 'color': '#2ecc71'},
            'random_forest': {'name': 'Random Forest', 'icon': '🌲', 'color': '#2ecc71'},
            'svm': {'name': 'SVM', 'icon': '📐', 'color': '#3498db'},
            'cnn': {'name': 'CNN', 'icon': '🧠', 'color': '#9b59b6'},
            'resnet': {'name': 'ResNet50', 'icon': '🎯', 'color': '#e74c3c'},
            'transfer': {'name': 'Transfer Learning', 'icon': '🎯', 'color': '#e74c3c'},
            'gradcam': {'name': 'Grad-CAM', 'icon': '🔬', 'color': '#f39c12'},
        }


# ============================================================================
# UTILITAIRES
# ============================================================================

def safe_float(val):
    """Conversion sécurisée en float (gère strings comme '94.79%')"""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        val = val.replace('%', '').replace(',', '.').strip()
        try:
            return float(val)
        except ValueError:
            return None
    return None


# ============================================================================
# MODELE RESNET50 (pour Grad-CAM)
# ============================================================================

if TORCH_AVAILABLE:
    class ResNet50Classifier(nn.Module):
        """
        Architecture ResNet50 compatible avec les poids sauvegardes.
        Les poids sont sauvegardes SANS prefixe 'resnet.' dans les notebooks.
        """
        def __init__(self, num_classes=4):
            super().__init__()
            # Charger ResNet50 directement (sans wrapper self.resnet)
            self.model = models.resnet50(weights=None)
            num_features = self.model.fc.in_features  # 2048
            # Classifieur identique aux notebooks (512 neurones, pas 256!)
            self.model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),  # 2048 -> 512
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)    # 512 -> 4
            )
        
        def forward(self, x):
            return self.model(x)
        
        def load_weights(self, state_dict):
            """Charge les poids avec mapping automatique"""
            self.model.load_state_dict(state_dict)
        
        @property
        def layer4(self):
            """Acces a layer4 pour Grad-CAM"""
            return self.model.layer4


    class GradCAM:
        """Grad-CAM pour visualisation des zones d'attention"""
        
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
            
            probs = torch.nn.functional.softmax(output, dim=1)
            confidence = probs[0, class_idx].item()
            
            self.model.zero_grad()
            one_hot = torch.zeros_like(output)
            one_hot[0, class_idx] = 1
            output.backward(gradient=one_hot, retain_graph=True)
            
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self.activations).sum(dim=1, keepdim=True)
            cam = torch.relu(cam)
            cam = cam.squeeze().cpu().numpy()
            cam = cv2.resize(cam, (img_tensor.shape[3], img_tensor.shape[2]))
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            
            return cam, class_idx, confidence
        
        def remove_hooks(self):
            for h in self.hooks:
                h.remove()


    @st.cache_resource
    def load_model(model_path):
        """Charge un modele ResNet50 (avec cache Streamlit)"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = ResNet50Classifier(num_classes=4)
        
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except Exception as e:
            raise RuntimeError(f"Impossible de charger {model_path}: {e}")
        
        # Extraire state_dict (gere dict ou state_dict direct)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif isinstance(checkpoint, dict) and any(k.startswith('conv1') or k.startswith('layer') for k in checkpoint.keys()):
            # C'est directement un state_dict
            state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        # Charger dans le modele
        model.load_weights(state_dict)
        model.to(device)
        model.eval()
        return model, device


    def apply_heatmap_overlay(image, heatmap, alpha=0.4, mask=None):
        """
        Superpose une heatmap sur une image.
        
        Args:
            image: Image PIL ou numpy array
            heatmap: Heatmap 2D normalisée [0, 1]
            alpha: Transparence de la heatmap
            mask: Masque optionnel pour limiter l'overlay aux zones pulmonaires
        """
        if isinstance(image, Image.Image):
            img_array = np.array(image.resize((299, 299)))
        else:
            img_array = cv2.resize(image, (299, 299))
        
        heatmap_resized = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
        heatmap_colored = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Si un masque est fourni, n'afficher la heatmap que sur les zones pulmonaires
        if mask is not None:
            if isinstance(mask, Image.Image):
                mask_array = np.array(mask.convert('L').resize((299, 299)))
            else:
                mask_array = cv2.resize(mask, (299, 299))
            
            mask_binary = (mask_array > 127).astype(np.float32)[:, :, np.newaxis]
            
            # Overlay uniquement sur les poumons, garder l'image originale ailleurs
            overlay = (
                img_array * (1 - alpha * mask_binary) + 
                heatmap_colored * alpha * mask_binary
            ).astype(np.uint8)
        else:
            overlay = (img_array * (1 - alpha) + heatmap_colored * alpha).astype(np.uint8)
        
        return overlay


    def apply_mask_to_image(image, mask):
        """Applique un masque binaire a une image"""
        img_array = np.array(image)
        mask_resized = mask.convert('L').resize(image.size, Image.BILINEAR)
        mask_array = np.array(mask_resized)
        mask_binary = (mask_array > 127).astype(np.uint8)
        masked = img_array * mask_binary[:, :, np.newaxis]
        return Image.fromarray(masked.astype(np.uint8))


    # Transform pour images
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def get_notebook_style(notebook_name: str) -> Dict:
    """Retourne le style associe a un notebook"""
    name_lower = notebook_name.lower()
    for key, style in Config.NOTEBOOK_STYLES.items():
        if key in name_lower:
            return style
    return {'name': notebook_name, 'icon': '📊', 'color': '#95a5a6'}


def load_all_results() -> Dict:
    """Charge tous les results.json de docs_auto/"""
    if not Config.DOCS_AUTO_DIR.exists():
        return {}
    
    results = {}
    for subdir in Config.DOCS_AUTO_DIR.iterdir():
        if not subdir.is_dir():
            continue
        results_file = subdir / "results.json"
        if results_file.exists():
            try:
                with open(results_file, 'r', encoding='utf-8') as f:
                    results[subdir.name] = json.load(f)
            except Exception:
                pass
    return results


def get_combined_results() -> Dict:
    """
    Combine les resultats ATTENDUS (ExpectedResults) avec les resultats REELS (docs_auto).
    
    Returns:
        Dict structure avec pour chaque modele:
        - expected: valeurs theoriques
        - actual: valeurs reelles (si executees)
        - status: comparaison
    """
    # Mapping notebook_id -> model_name dans ExpectedResults
    NOTEBOOK_TO_MODEL = {
        '03a_ml_classique': {
            'Random Forest': 'RANDOM_FOREST',
            'SVM': 'SVM',
        },
        '03b_ml_classique_masked': {
            'Random Forest': 'RANDOM_FOREST_MASKED',
            'SVM': 'SVM_MASKED',
        },
        '04_cnn': {
            'CNN Custom': 'CNN_CUSTOM',
        },
        '04_cnn_masked': {
            'CNN Custom': 'CNN_CUSTOM_MASKED',
        },
        '05a_resnet50': {
            'ResNet50': 'RESNET50',
        },
        '05b_resnet50_masked': {
            'ResNet50': 'RESNET50_MASKED',
        },
        # Fallback pour anciens noms
        '05_resnet50': {
            'ResNet50': 'RESNET50',
        },
    }
    
    # Structure de resultats
    combined = {
        'Random Forest': {
            'display_name': 'Random Forest',
            'icon': '🌲',
            'expected': {},
            'actual': {},
            'masked_expected': {},
            'masked_actual': {},
        },
        'SVM': {
            'display_name': 'SVM',
            'icon': '📐',
            'expected': {},
            'actual': {},
            'masked_expected': {},
            'masked_actual': {},
        },
        'CNN Custom': {
            'display_name': 'CNN Custom',
            'icon': '🧠',
            'expected': {},
            'actual': {},
            'masked_expected': {},
            'masked_actual': {},
        },
        'ResNet50': {
            'display_name': 'ResNet50',
            'icon': '🎯',
            'expected': {},
            'actual': {},
            'masked_expected': {},
            'masked_actual': {},
        },
    }
    
    # Charger les valeurs attendues depuis ExpectedResults
    if CONFIG_AVAILABLE:
        for model_display, data in combined.items():
            # Brut
            model_key = model_display.upper().replace(' ', '_')
            expected_data = getattr(ExpectedResults, model_key, None)
            if expected_data:
                data['expected'] = expected_data
            
            # Masque
            masked_key = f"{model_key}_MASKED"
            masked_data = getattr(ExpectedResults, masked_key, None)
            if masked_data:
                data['masked_expected'] = masked_data
    
    # Charger les resultats reels depuis docs_auto
    all_results = load_all_results()
    
    for notebook_id, results in all_results.items():
        metrics = results.get('metrics', {})
        
        # Determiner le mapping
        mapping = NOTEBOOK_TO_MODEL.get(notebook_id, {})
        
        for metric_name, metric_data in metrics.items():
            # Extraire la valeur
            if isinstance(metric_data, dict):
                value = metric_data.get('value')
                model_from_metric = metric_data.get('model')
            else:
                value = metric_data
                model_from_metric = None
            
            # Trouver le modele correspondant
            for model_display in combined.keys():
                if model_from_metric and model_from_metric.replace('_', ' ').title() in model_display:
                    target = combined[model_display]
                    if 'masked' in notebook_id.lower():
                        target['masked_actual'][metric_name] = value
                    else:
                        target['actual'][metric_name] = value
    
    return combined


def render_comparison_table(combined_results: Dict):
    """Affiche le tableau comparatif attendu vs reel."""
    
    if not CONFIG_AVAILABLE:
        st.warning("Module config non disponible - affichage des valeurs de reference uniquement")
        return
    
    st.subheader("📊 Comparaison Attendu vs Réel")
    
    st.markdown("""
    Ce tableau compare les **performances attendues** (basées sur la littérature scientifique)
    avec les **résultats réels** obtenus lors de l'exécution des notebooks.
    
    | Statut | Signification |
    |--------|---------------|
    | ✅ | Résultat conforme aux attentes (dans la tolérance) |
    | 🎯 | Résultat supérieur aux attentes |
    | ⚠️ | Résultat inférieur aux attentes |
    | ⏳ | En attente d'exécution |
    """)
    
    # Construire le tableau
    rows = []
    
    for model_name, data in combined_results.items():
        icon = data.get('icon', '')
        expected = data.get('expected', {})
        actual = data.get('actual', {})
        
        # Accuracy Test
        acc_expected = expected.get(MetricNames.ACCURACY_TEST, {})
        acc_actual = actual.get(MetricNames.ACCURACY_TEST) if actual else None
        
        if acc_expected:
            exp_val = acc_expected.get('expected', '-')
            tol = acc_expected.get('tolerance', 0)
            source = acc_expected.get('source', '')
            
            if acc_actual is not None:
                delta = acc_actual - exp_val
                if abs(delta) <= tol:
                    status = "✅" if delta >= 0 else "✅"
                else:
                    status = "🎯" if delta > 0 else "⚠️"
                actual_str = f"{acc_actual:.2f}%"
                delta_str = f"{delta:+.2f}%"
            else:
                status = "⏳"
                actual_str = "—"
                delta_str = "—"
            
            rows.append({
                'Modèle': f"{icon} {model_name}",
                'Métrique': 'Accuracy Test',
                'Attendu': f"~{exp_val:.0f}% (±{tol:.0f}%)",
                'Réel': actual_str,
                'Delta': delta_str,
                'Statut': status,
                'Source': source[:50] + '...' if len(source) > 50 else source
            })
    
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, width='stretch', hide_index=True)
    else:
        st.info("Aucune donnée à afficher. Exécutez les notebooks pour générer les résultats.")


def load_markdown_files(directory: Path) -> List[Dict]:
    """Charge les fichiers markdown d'un repertoire"""
    docs = []
    if not directory.exists():
        return docs
    
    # Mapping des noms de notebooks vers titres lisibles (avec numeros pour chronologie)
    NOTEBOOK_TITLES = {
        '00_setup': '00 - Setup',
        '01_eda': '01 - Exploration (EDA)',
        '02_preprocessing': '02 - Preprocessing',
        '03a_ml_classique': '03a - ML Classique (Brut)',
        '03b_ml_classique_masked': '03b - ML Classique (Masqué)',
        '04_cnn': '04 - CNN Custom',
        '05_resnet50': '05 - ResNet50',
        '06_gradcam': '06 - Grad-CAM',
    }
    
    md_files = sorted(directory.glob("**/*.md"))
    
    for md_file in md_files:
        if md_file.name in ['INDEX.md']:
            continue
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception:
            continue
        
        # Extraire titre du markdown
        title_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
        title = title_match.group(1) if title_match else md_file.stem
        
        parent_name = md_file.parent.name if md_file.parent != directory else None
        
        # Utiliser le mapping pour un titre lisible
        if parent_name and parent_name in NOTEBOOK_TITLES:
            display_title = NOTEBOOK_TITLES[parent_name]
        elif parent_name:
            # Fallback : utiliser parent_name nettoyé
            display_title = parent_name.replace('_', ' ').title()
        else:
            display_title = title
        
        docs.append({
            'filename': md_file.name,
            'title': display_title,
            'original_title': title,
            'notebook': parent_name,
            'content': content,
            'path': md_file
        })
    
    return docs


def render_markdown_with_images(content: str, base_path: Path):
    """Affiche le markdown avec images"""
    # Supprimer titre principal
    content = re.sub(r'^#\s+.+$', '', content, flags=re.MULTILINE)
    
    parts = []
    last_end = 0
    
    for match in re.finditer(r'!\[([^\]]*)\]\(([^)]+)\)', content):
        text_before = content[last_end:match.start()]
        if text_before.strip():
            parts.append(('text', text_before))
        
        alt_text = match.group(1)
        img_path = match.group(2)
        parts.append(('image', img_path, alt_text))
        last_end = match.end()
    
    if last_end < len(content):
        remaining = content[last_end:]
        if remaining.strip():
            parts.append(('text', remaining))
    
    for part in parts:
        if part[0] == 'text':
            st.markdown(part[1], unsafe_allow_html=True)
        elif part[0] == 'image':
            img_path_str = part[1]
            alt_text = part[2] if len(part) > 2 else ""
            
            # Chercher l'image
            possible_paths = [
                base_path.parent / img_path_str,
                base_path.parent.parent / img_path_str,
                Config.BASE_DIR / img_path_str,
            ]
            
            img_found = False
            for img_path in possible_paths:
                if img_path.exists():
                    try:
                        st.image(str(img_path), caption=alt_text, width='stretch')
                        img_found = True
                        break
                    except Exception:
                        pass
            
            if not img_found:
                st.caption(f"[Image: {img_path_str}]")


def is_prediction_correct(predicted_class: str, ground_truth_folder: str) -> bool:
    """Verifie si la prediction est correcte"""
    pred_normalized = predicted_class.replace('_', ' ').lower()
    gt_normalized = ground_truth_folder.replace('_', ' ').lower()
    return pred_normalized == gt_normalized


# ============================================================================
# PAGE: ACCUEIL
# ============================================================================

def render_home_page():
    """Page d'accueil avec presentation du projet"""
    
    st.title("Detection de Pathologies Pulmonaires")
    st.markdown("### Deep Learning applique a l'imagerie medicale")
    st.markdown("---")
    
    # Colonnes principales
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ## Objectif du Projet
        
        Developper un systeme automatise de **detection et classification** de pathologies 
        pulmonaires a partir de radiographies thoraciques (X-Ray).
        
        Le systeme doit etre capable de distinguer 4 categories :
        - **COVID-19** : Infection virale SARS-CoV-2
        - **Lung Opacity** : Opacites pulmonaires diverses
        - **Normal** : Radiographie saine
        - **Viral Pneumonia** : Pneumonie virale (non-COVID)
        
        ---
        
        ## Dataset
        
        **COVID-19 Radiography Database** (Kaggle)
        
        | Caracteristique | Valeur |
        |-----------------|--------|
        | Total images | 21,165 |
        | Resolution | 299 x 299 pixels |
        | Classes | 4 |
        | Masques | Disponibles |
        | Ratio desequilibre | 7.6:1 |
        
        ---
        
        ## Resultats Cles
        """)
        
        # Tableau resultats
        results_df = pd.DataFrame([
            {'Modele': 'Random Forest + HOG', 'Accuracy': '79.97%', 'Delta Masque': '-7.07%', 'Robustesse': '⚠️'},
            {'Modele': 'SVM + HOG', 'Accuracy': '80.48%', 'Delta Masque': '-8.62%', 'Robustesse': '⚠️'},
            {'Modele': 'CNN Custom (8 couches)', 'Accuracy': '81.10%', 'Delta Masque': '-', 'Robustesse': '-'},
            {'Modele': 'ResNet50 (Transfer Learning)', 'Accuracy': '94.79%', 'Delta Masque': '-2.47%', 'Robustesse': '✅'},
        ])
        
        st.dataframe(results_df, width='stretch', hide_index=True)
        
        st.info("""
        **Interpretation du Delta Masque** : Difference de performance entre images brutes et 
        images masquees (poumons isoles). Un faible delta indique que le modele detecte les 
        vraies pathologies et non les artefacts d'equipement.
        """)
    
    with col2:
        st.markdown("### Equipe")
        
        st.markdown("""
        **Benjamin**  
        **Payam**  
        **Dominique**
        """)
        
        st.caption("Master AI & Data Science")
        st.caption("DataScientest 2024-25")
        
        st.markdown("---")
        
        st.markdown("### Metriques ResNet50")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Accuracy", "94.79%")
            st.metric("Precision", "0.948")
        with col_b:
            st.metric("Recall", "0.943")
            st.metric("F1-Score", "0.945")
        
        st.markdown("---")
        
        st.markdown("### Validation Anti-Biais")
        st.metric("Delta ResNet50", "-2.47%", help="Faible = robuste")
        st.metric("Delta ML Classique", "-7 a -8%", delta_color="inverse")
        
        st.success("ResNet50 detecte les pathologies, pas les artefacts")


# ============================================================================
# PAGE: METHODOLOGIE
# ============================================================================

def render_methodology_page():
    """Page methodologie avec pipeline complet"""
    
    st.title("Methodologie")
    st.markdown("### Pipeline complet du projet")
    st.markdown("---")
    
    # Pipeline visuel
    st.markdown("## Pipeline de Traitement")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown("### 1. Donnees")
        st.markdown("""
        - Chargement images
        - Exploration EDA
        - Analyse desequilibre
        """)
    
    with col2:
        st.markdown("### 2. Preprocessing")
        st.markdown("""
        - Normalisation
        - Augmentation
        - Split train/val/test
        """)
    
    with col3:
        st.markdown("### 3. Modelisation")
        st.markdown("""
        - ML Classique (RF, SVM)
        - CNN Custom
        - ResNet50 (Transfer)
        """)
    
    with col4:
        st.markdown("### 4. Evaluation")
        st.markdown("""
        - Accuracy, F1-Score
        - Matrice confusion
        - Validation biais
        """)
    
    with col5:
        st.markdown("### 5. Interpretation")
        st.markdown("""
        - Grad-CAM
        - SHAP
        - Validation clinique
        """)
    
    st.markdown("---")
    
    # Approches comparees
    st.markdown("## Approches Comparees")
    
    tab1, tab2, tab3 = st.tabs(["ML Classique", "CNN Custom", "ResNet50"])
    
    with tab1:
        st.markdown("""
        ### Random Forest + SVM avec HOG
        
        **HOG (Histogram of Oriented Gradients)** : Descripteur de features qui capture 
        les contours d'une image en analysant les gradients locaux.
        
        **Avantages** :
        - Rapide a entrainer
        - Interpretable
        - Pas besoin de GPU
        
        **Limites** :
        - Features predefinies et figees
        - Ne peut pas apprendre de patterns specifiques
        - Sensible aux artefacts d'equipement (Delta -7 a -8%)
        """)
    
    with tab2:
        st.markdown("""
        ### CNN Custom 8 Couches
        
        **Architecture** :
        - Conv1 (32 filtres) puis Pool1
        - Conv2 (64 filtres) puis Pool2
        - Conv3 (128 filtres) puis Pool3
        - Dense puis Sortie (4 classes)
        
        **Avantages** :
        - Apprend ses propres features
        - Meilleur que ML classique
        
        **Limites** :
        - Vanishing gradient au-dela de 8-10 couches
        - Pas de transfer learning
        - Necessite beaucoup de donnees
        """)
    
    with tab3:
        st.markdown("""
        ### ResNet50 avec Transfer Learning
        
        **Skip Connections** : Permettent de contourner le probleme du vanishing gradient
        en creant des "autoroutes" pour l'information.
        
        **Transfer Learning** : Pre-entraine sur ImageNet (1.2M images, 1000 classes).
        Le modele sait deja reconnaitre des patterns visuels fondamentaux.
        
        **Notre Architecture** :
        - ResNet50 backbone : 2048 features
        - Dropout(0.5) : regularisation
        - Linear(2048 vers 256) + ReLU
        - Dropout(0.3)
        - Linear(256 vers 4) : classification
        
        **Resultats** : 94.79% accuracy, Delta -2.47% (robuste aux biais)
        """)
    
    st.markdown("---")
    
    # Validation Anti-Biais
    st.markdown("## Protocole de Validation Anti-Biais")
    
    st.markdown("""
    Un risque majeur en imagerie medicale est que le modele apprenne des **biais d'equipement** 
    (electrodes, marqueurs, logos d'hopitaux) plutot que les vraies pathologies.
    
    ### Notre Protocole
    
    1. Entrainer chaque modele sur **images brutes** (completes)
    2. Entrainer chaque modele sur **images masquees** (poumons isoles)
    3. Comparer les performances (Delta)
    
    ### Interpretation
    
    | Delta | Signification |
    |-------|---------------|
    | Faible (< 3%) | Modele robuste, detecte les vraies pathologies |
    | Eleve (> 5%) | Modele sensible aux artefacts hors poumons |
    """)
    
    # Graphique comparatif
    fig = go.Figure()
    
    models = ['Random Forest', 'SVM', 'ResNet50']
    brut = [79.97, 80.48, 94.79]
    masked = [72.90, 71.86, 92.32]
    
    fig.add_trace(go.Bar(name='Images Brutes', x=models, y=brut, marker_color='steelblue'))
    fig.add_trace(go.Bar(name='Images Masquees', x=models, y=masked, marker_color='coral'))
    
    fig.update_layout(
        barmode='group',
        yaxis_range=[60, 100],
        yaxis_title='Accuracy (%)',
        title='Comparaison Brut vs Masque'
    )
    
    st.plotly_chart(fig, width='stretch')


# ============================================================================
# PAGE: RESULTATS
# ============================================================================

def render_results_page():
    """Page resultats avec comparaison des modeles - attendu vs reel"""
    
    st.title("Résultats")
    st.markdown("### Comparaison des performances : Attendu vs Réel")
    st.markdown("---")
    
    # Explication du tableau
    st.markdown("""
    Ce tableau compare les **performances attendues** (basées sur la littérature et nos hypothèses)
    avec les **résultats réels** obtenus lors de l'exécution des notebooks.
    
    | Statut | Signification |
    |--------|---------------|
    | ✅ | Résultat conforme aux attentes |
    | 🎯 | Résultat supérieur aux attentes |
    | ⚠️ | Résultat inférieur aux attentes |
    | ⏳ | En attente d'exécution du notebook |
    """)
    
    # Charger resultats combines
    all_results = load_all_results()
    
    # =========================================================================
    # TABLEAU COMPARATIF PRINCIPAL
    # =========================================================================
    st.markdown("## 📊 Tableau Comparatif")
    
    # Définir les modèles et leurs attentes
    models_config = [
        {
            'name': 'Random Forest',
            'icon': '🌲',
            'expected_model': 'RANDOM_FOREST',
            'notebook_id': '03a_ml_classique',
            'metric_key': 'RF Test Accuracy',  # Clé dans le notebook
        },
        {
            'name': 'SVM',
            'icon': '📐', 
            'expected_model': 'SVM',
            'notebook_id': '03a_ml_classique',
            'metric_key': 'SVM Test Accuracy',
        },
        {
            'name': 'CNN Custom',
            'icon': '🧠',
            'expected_model': 'CNN_CUSTOM',
            'notebook_id': '04_cnn',
            'metric_key': 'accuracy_test',
        },
        {
            'name': 'ResNet50',
            'icon': '🎯',
            'expected_model': 'RESNET50',
            'notebook_id': '05_resnet50',
            'metric_key': 'accuracy_test',
        },
    ]
    
    comparison_data = []
    
    for model in models_config:
        # Valeur attendue
        if CONFIG_AVAILABLE:
            expected_data = getattr(ExpectedResults, model['expected_model'], {})
            acc_expected = expected_data.get(MetricNames.ACCURACY_TEST, {})
            exp_val = acc_expected.get('expected')
            tolerance = acc_expected.get('tolerance', 0)
            source = acc_expected.get('source', '')
        else:
            exp_val = None
            tolerance = 0
            source = ''
        
        # Valeur réelle depuis docs_auto
        actual_val = None
        notebook_results = all_results.get(model['notebook_id'], {})
        if notebook_results:
            metrics = notebook_results.get('metrics', {})
            # Chercher la métrique
            for key in [model['metric_key'], MetricNames.ACCURACY_TEST, 'accuracy_test', 'Test Accuracy']:
                if key in metrics:
                    metric_data = metrics[key]
                    if isinstance(metric_data, dict):
                        actual_val = metric_data.get('value')
                    else:
                        actual_val = metric_data
                    break
        
        # Conversion sécurisée en float
        actual_val = safe_float(actual_val)
        exp_val = safe_float(exp_val)
        
        # Calculer statut
        if actual_val is not None and exp_val is not None:
            delta = actual_val - exp_val
            if abs(delta) <= tolerance:
                status = "✅"
            elif delta > 0:
                status = "🎯"
            else:
                status = "⚠️"
            actual_str = f"{actual_val:.2f}%"
            delta_str = f"{delta:+.2f}%"
        elif actual_val is not None:
            status = "ℹ️"
            actual_str = f"{actual_val:.2f}%"
            delta_str = "—"
        else:
            status = "⏳"
            actual_str = "—"
            delta_str = "—"
        
        comparison_data.append({
            'Modèle': f"{model['icon']} {model['name']}",
            'Attendu': f"~{exp_val:.0f}% (±{tolerance:.0f}%)" if exp_val else "—",
            'Réel': actual_str,
            'Delta': delta_str,
            'Statut': status,
        })
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, width='stretch', hide_index=True)
    
    # =========================================================================
    # GRAPHIQUES
    # =========================================================================
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Accuracy par Modèle")
        
        fig1 = go.Figure()
        
        # Données attendues
        if CONFIG_AVAILABLE:
            expected_vals = []
            for model in models_config:
                exp_data = getattr(ExpectedResults, model['expected_model'], {})
                acc = exp_data.get(MetricNames.ACCURACY_TEST, {}).get('expected', 0)
                expected_vals.append(acc)
            
            fig1.add_trace(go.Bar(
                name='Attendu',
                x=[m['name'] for m in models_config],
                y=expected_vals,
                marker_color='lightgray',
                opacity=0.7
            ))
        
        # Données réelles
        actual_vals = []
        for model in models_config:
            notebook_results = all_results.get(model['notebook_id'], {})
            val = None
            if notebook_results:
                metrics = notebook_results.get('metrics', {})
                for key in [model['metric_key'], MetricNames.ACCURACY_TEST]:
                    if key in metrics:
                        metric_data = metrics[key]
                        val = metric_data.get('value') if isinstance(metric_data, dict) else metric_data
                        break
            # Conversion en float
            val = safe_float(val) if val else 0
            actual_vals.append(val if val else 0)
        
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c']
        fig1.add_trace(go.Bar(
            name='Réel',
            x=[m['name'] for m in models_config],
            y=actual_vals,
            marker_color=colors,
            text=[f"{v:.1f}%" if v and v > 0 else "—" for v in actual_vals],
            textposition='outside'
        ))
        
        fig1.update_layout(
            barmode='group',
            yaxis_range=[0, 105],
            yaxis_title='Accuracy (%)',
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig1, width='stretch')
    
    with col2:
        st.markdown("### Sources des Attentes")
        
        st.markdown("Les valeurs attendues sont basées sur :")
        
        for model in models_config:
            if CONFIG_AVAILABLE:
                exp_data = getattr(ExpectedResults, model['expected_model'], {})
                acc = exp_data.get(MetricNames.ACCURACY_TEST, {})
                source = acc.get('source', 'Non spécifié')
                st.markdown(f"**{model['icon']} {model['name']}** : {source}")
    
    st.markdown("---")
    
    # =========================================================================
    # NOTE METHODOLOGIQUE
    # =========================================================================
    st.markdown("## 📝 Note Méthodologique")
    
    st.info("""
    **Transparence scientifique** : Ce dashboard distingue clairement :
    - **Valeurs attendues** : hypothèses basées sur la littérature, définies *avant* l'exécution
    - **Valeurs réelles** : résultats mesurés lors de l'exécution des notebooks
    
    Cette approche garantit l'honnêteté intellectuelle de notre démarche expérimentale.
    Les écarts entre attendu et réel sont documentés et analysés.
    """)


# ============================================================================
# PAGE: VALIDATION BIAIS
# ============================================================================

def render_bias_validation_page():
    """Page validation anti-biais avec valeurs attendues vs reelles"""
    
    st.title("Validation Anti-Biais")
    st.markdown("### Comparaison Brut vs Masqué : Attendu vs Réel")
    st.markdown("---")
    
    # Explication
    st.markdown("""
    ## Pourquoi cette Validation ?
    
    En imagerie médicale, un modèle peut "tricher" en apprenant à reconnaître :
    - Les électrodes de monitoring
    - Les marqueurs radio-opaques
    - Les logos d'hôpitaux
    - Les artefacts d'équipement
    
    Ces éléments sont corrélés aux pathologies (patients COVID plus souvent en soins intensifs) 
    mais ne sont pas les vraies causes de la maladie.
    
    **Notre solution** : Comparer les performances sur images complètes vs images masquées 
    (uniquement les poumons).
    
    ### Hypothèse à Valider
    
    | Delta Brut-Masqué | Interprétation |
    |-------------------|----------------|
    | < 3% | ✅ Modèle robuste - détecte les vraies pathologies |
    | 3-5% | ⚠️ Sensibilité modérée aux artefacts |
    | > 5% | ❌ Modèle utilise les artefacts d'équipement |
    """)
    
    st.markdown("---")
    
    # Charger résultats depuis docs_auto
    all_results = load_all_results()
    
    # =========================================================================
    # FALLBACK : Charger depuis error_analysis_summary.json si disponible
    # =========================================================================
    error_analysis_data = None
    error_analysis_found_path = None
    
    # Chercher dans plusieurs emplacements possibles
    possible_paths = [
        Config.OUTPUTS_DIR / "error_analysis_summary.json",
        Config.BASE_DIR / "outputs" / "error_analysis_summary.json",
        Config.BASE_DIR / "error_analysis_summary.json",
        Path("outputs") / "error_analysis_summary.json",
        Path("error_analysis_summary.json"),
    ]
    
    for path in possible_paths:
        if path.exists():
            try:
                with open(path, 'r') as f:
                    error_analysis_data = json.load(f)
                error_analysis_found_path = path
                break
            except Exception:
                pass
    
    # Afficher l'origine des données
    if error_analysis_data:
        st.success(f"📊 **Données ResNet50 chargées** depuis `{error_analysis_found_path}`")
    elif all_results:
        st.info("📊 **Source des données** : `docs_auto/` (exporté par les notebooks)")
    else:
        with st.expander("⚠️ **Données manquantes** - Cliquez pour voir les détails", expanded=True):
            st.markdown(f"""
            **Chemins recherchés :**
            """)
            for p in possible_paths:
                status = "✅" if p.exists() else "❌"
                st.markdown(f"- {status} `{p}`")
            
            st.markdown("""
            ---
            **Pour remplir ce tableau :**
            
            1. **Option rapide** : Exécutez `generate_error_analysis.py` pour ResNet50
            2. **Option complète** : Exécutez les notebooks :
               - `03a_ML_Classique.ipynb` + `03b_ML_Classique_Masked.ipynb`
               - `05_ResNet50.ipynb` + `05b_ResNet50_Masked.ipynb`
            """)
    
    
    # Configuration des modèles pour validation biais
    bias_models = [
        {
            'name': 'Random Forest',
            'icon': '🌲',
            'expected_brut': 'RANDOM_FOREST',
            'expected_masked': 'RANDOM_FOREST_MASKED',
            'notebook_brut': '03a_ml_classique',
            'notebook_masked': '03b_ml_classique_masked',
            'metric_key': 'RF Test Accuracy',
        },
        {
            'name': 'SVM',
            'icon': '📐',
            'expected_brut': 'SVM',
            'expected_masked': 'SVM_MASKED',
            'notebook_brut': '03a_ml_classique',
            'notebook_masked': '03b_ml_classique_masked',
            'metric_key': 'SVM Test Accuracy',
        },
        {
            'name': 'ResNet50',
            'icon': '🎯',
            'expected_brut': 'RESNET50',
            'expected_masked': 'RESNET50_MASKED',
            'notebook_brut': '05_resnet50',
            'notebook_masked': '05b_resnet50_masked',
            'metric_key': 'accuracy_test',
            'use_error_analysis': True,  # Utiliser error_analysis_summary.json comme fallback
        },
    ]
    
    # =========================================================================
    # TABLEAU COMPARATIF BIAIS
    # =========================================================================
    st.markdown("## 📊 Résultats de Validation")
    
    comparison_data = []
    
    for model in bias_models:
        # Valeurs attendues
        if CONFIG_AVAILABLE:
            exp_brut = getattr(ExpectedResults, model['expected_brut'], {})
            exp_masked = getattr(ExpectedResults, model['expected_masked'], {})
            
            expected_brut_acc = exp_brut.get(MetricNames.ACCURACY_TEST, {}).get('expected')
            expected_masked_acc = exp_masked.get(MetricNames.ACCURACY_TEST, {}).get('expected')
            expected_delta_data = exp_masked.get(MetricNames.DELTA_MASK, {})
            expected_delta = expected_delta_data.get('expected')
            delta_tolerance = expected_delta_data.get('tolerance', 2)
        else:
            expected_brut_acc = None
            expected_masked_acc = None
            expected_delta = None
            delta_tolerance = 2
        
        # Valeurs réelles
        actual_brut = None
        actual_masked = None
        
        # =====================================================================
        # FALLBACK pour ResNet50 : utiliser error_analysis_summary.json
        # =====================================================================
        if model.get('use_error_analysis') and error_analysis_data:
            scenarios = error_analysis_data.get('scenarios', {})
            a_data = scenarios.get('A_brut_brut', {})
            b_data = scenarios.get('B_masked_masked', {})
            
            actual_brut = a_data.get('accuracy')
            actual_masked = b_data.get('accuracy')
        
        # =====================================================================
        # Sinon : charger depuis docs_auto
        # =====================================================================
        if actual_brut is None:
            nb_brut = all_results.get(model['notebook_brut'], {})
            if nb_brut:
                metrics = nb_brut.get('metrics', {})
                for key in [model['metric_key'], MetricNames.ACCURACY_TEST]:
                    if key in metrics:
                        m = metrics[key]
                        actual_brut = m.get('value') if isinstance(m, dict) else m
                        break
        
        if actual_masked is None:
            nb_masked = all_results.get(model['notebook_masked'], {})
            if nb_masked:
                metrics = nb_masked.get('metrics', {})
                for key in [model['metric_key'], MetricNames.ACCURACY_TEST]:
                    if key in metrics:
                        m = metrics[key]
                        actual_masked = m.get('value') if isinstance(m, dict) else m
                        break
        
        # Conversion en float
        actual_brut = safe_float(actual_brut)
        actual_masked = safe_float(actual_masked)
        
        # Calcul delta réel
        if actual_brut is not None and actual_masked is not None:
            actual_delta = actual_masked - actual_brut
            
            # Statut basé sur le seuil de robustesse
            if abs(actual_delta) < 3:
                status = "✅ Robuste"
            elif abs(actual_delta) < 5:
                status = "⚠️ Sensible"
            else:
                status = "❌ Biaisé"
        else:
            actual_delta = None
            status = "⏳ En attente"
        
        comparison_data.append({
            'Modèle': f"{model['icon']} {model['name']}",
            'Brut Attendu': f"~{expected_brut_acc:.0f}%" if expected_brut_acc else "—",
            'Brut Réel': f"{actual_brut:.2f}%" if actual_brut else "⏳",
            'Masqué Attendu': f"~{expected_masked_acc:.0f}%" if expected_masked_acc else "—",
            'Masqué Réel': f"{actual_masked:.2f}%" if actual_masked else "⏳",
            'Delta Attendu': f"~{expected_delta:.0f}%" if expected_delta else "—",
            'Delta Réel': f"{actual_delta:+.2f}%" if actual_delta is not None else "⏳",
            'Statut': status,
        })
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, width='stretch', hide_index=True)
    
    st.markdown("---")
    
    # =========================================================================
    # GRAPHIQUE COMPARATIF
    # =========================================================================
    st.markdown("## 📈 Visualisation des Deltas")
    
    fig = go.Figure()
    
    model_names = [m['name'] for m in bias_models]
    
    # Deltas attendus
    if CONFIG_AVAILABLE:
        expected_deltas = []
        for model in bias_models:
            exp_masked = getattr(ExpectedResults, model['expected_masked'], {})
            delta = exp_masked.get(MetricNames.DELTA_MASK, {}).get('expected', 0)
            expected_deltas.append(delta)
        
        fig.add_trace(go.Bar(
            name='Delta Attendu',
            x=model_names,
            y=expected_deltas,
            marker_color='lightgray',
            opacity=0.7
        ))
    
    # Deltas réels
    actual_deltas = []
    delta_colors = []
    for model in bias_models:
        actual_brut = None
        actual_masked = None
        
        nb_brut = all_results.get(model['notebook_brut'], {})
        nb_masked = all_results.get(model['notebook_masked'], {})
        
        if nb_brut:
            metrics = nb_brut.get('metrics', {})
            for key in [model['metric_key'], MetricNames.ACCURACY_TEST]:
                if key in metrics:
                    m = metrics[key]
                    actual_brut = m.get('value') if isinstance(m, dict) else m
                    break
        
        if nb_masked:
            metrics = nb_masked.get('metrics', {})
            for key in [model['metric_key'], MetricNames.ACCURACY_TEST]:
                if key in metrics:
                    m = metrics[key]
                    actual_masked = m.get('value') if isinstance(m, dict) else m
                    break
        
        # Conversion en float
        actual_brut = safe_float(actual_brut)
        actual_masked = safe_float(actual_masked)
        
        if actual_brut and actual_masked:
            delta = actual_masked - actual_brut
            actual_deltas.append(delta)
            # Couleur selon robustesse
            if abs(delta) < 3:
                delta_colors.append('#2ecc71')  # Vert
            elif abs(delta) < 5:
                delta_colors.append('#f39c12')  # Orange
            else:
                delta_colors.append('#e74c3c')  # Rouge
        else:
            actual_deltas.append(0)
            delta_colors.append('lightgray')
    
    fig.add_trace(go.Bar(
        name='Delta Réel',
        x=model_names,
        y=actual_deltas,
        marker_color=delta_colors,
        text=[f"{d:+.2f}%" if d != 0 else "—" for d in actual_deltas],
        textposition='outside'
    ))
    
    fig.update_layout(
        barmode='group',
        yaxis_title='Delta (%)',
        yaxis_range=[-12, 2],
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    
    # Ligne seuil de robustesse
    fig.add_hline(y=-3, line_dash="dash", line_color="green",
                  annotation_text="Seuil robustesse (-3%)")
    
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # =========================================================================
    # CONCLUSION DYNAMIQUE
    # =========================================================================
    st.markdown("## 📝 Conclusion")
    
    # Vérifier si on a des résultats réels
    has_results = any(
        all_results.get(m['notebook_brut']) and all_results.get(m['notebook_masked'])
        for m in bias_models
    )
    
    if has_results:
        st.success("""
        **Résultats de la validation biais disponibles.**
        
        Consultez le tableau ci-dessus pour voir quels modèles sont robustes 
        et lesquels sont sensibles aux artefacts d'équipement.
        """)
    else:
        st.info("""
        **En attente d'exécution des notebooks.**
        
        Pour obtenir les résultats de validation :
        1. Exécuter `03a_ML_Classique.ipynb` (images brutes)
        2. Exécuter `03b_ML_Classique_Masked.ipynb` (images masquées)
        3. Exécuter les notebooks CNN et ResNet50 (versions brutes et masquées)
        
        Les valeurs attendues sont basées sur nos hypothèses et la littérature scientifique.
        """)


# ============================================================================
# PAGE: GRAD-CAM
# ============================================================================

def render_gradcam_page():
    """Page Grad-CAM avec prediction 3 colonnes"""
    
    st.title("Grad-CAM : Interpretabilite")
    st.markdown("### Visualisation des zones d'attention du modele")
    st.markdown("---")
    st.markdown("### Infos")

    if not TORCH_AVAILABLE:
        st.error("PyTorch non disponible. Installez torch et torchvision pour utiliser Grad-CAM.")
        return
    
    # =========================================================================
    # OPTIONS DE DEBUG
    # =========================================================================
    with st.sidebar.expander("🔧 Options avancées"):
        img_size = st.selectbox(
            "Taille d'image (debug)",
            options=[299, 224, 256],
            index=0,  # Par défaut 299 (notre entraînement TFE)
            help="Nos modèles ResNet50 TFE sont entraînés avec 299x299"
        )
        st.caption(f"Taille actuelle : {img_size}x{img_size}")
    
    # Créer les transforms avec la taille sélectionnée
    img_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Verifier les modeles
    # Noms alignes avec les notebooks 05_ResNet50 et 05b_ResNet50_Masked
    model_brut_candidates = ['resnet50_best.pth', 'resnet50_phase2_best.pth', 'resnet50_phase1.pth']
    model_masked_candidates = ['resnet50_masked_best.pth', 'resnet50_masked_phase1.pth']
    
    model_brut_path = None
    model_masked_path = None
    
    for name in model_brut_candidates:
        path = Config.MODELS_DIR / name
        if path.exists():
            model_brut_path = path
            break
    
    for name in model_masked_candidates:
        path = Config.MODELS_DIR / name
        if path.exists():
            model_masked_path = path
            break
    
    if not model_brut_path:
        st.warning(f"Modele brut non trouve dans {Config.MODELS_DIR}")
        st.info(f"Fichiers attendus : {model_brut_candidates}")
        return
    
    if not model_masked_path:
        st.warning(f"Modele masque non trouve dans {Config.MODELS_DIR}")
        st.info(f"Fichiers attendus : {model_masked_candidates}")
        return
    
    # Charger les modeles
    with st.spinner("Chargement des modeles..."):
        model_brut, device = load_model(model_brut_path)
        model_masked, _ = load_model(model_masked_path)
    
    # Afficher statut
    col1, col2, col3 = st.columns(3)
    with col1:
        st.success(f"Charges sur {device}")
    with col2:
        st.info(f"Brut: `{model_brut_path.name}`")
    with col3:
        st.info(f"Masque: `{model_masked_path.name}`")
    
    st.markdown("---")
    
    # Selection de l'image
    st.subheader("Selection de l'image")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        selected_class = st.selectbox("Classe", list(Config.CLASS_FOLDERS.keys()))
    
    # Trouver les images
    folder_name = Config.CLASS_FOLDERS[selected_class]
    class_dir = Config.DATA_DIR / folder_name
    img_dir = class_dir / "images"
    
    if not img_dir.exists():
        st.error(f"Dossier images non trouve: {img_dir}")
        st.info("Verifiez le chemin DATA_DIR dans la configuration.")
        return
    
    images = sorted(img_dir.glob("*.png"))
    
    if not images:
        st.warning(f"Aucune image trouvee dans {img_dir}")
        return
    
    with col2:
        img_names = [f.name for f in images]
        selected_idx = st.selectbox("Image", range(len(images)), format_func=lambda i: img_names[i])
    
    with col3:
        st.metric("Images disponibles", f"{len(images)}")
    
    img_path = images[selected_idx]
    mask_dir = class_dir / "masks"
    mask_path = mask_dir / img_path.name
    
    # Charger image et masque
    img_original = Image.open(img_path).convert('RGB')
    
    # IMPORTANT: Convertir en grayscale puis dupliquer en 3 canaux
    # (identique au preprocessing utilisé à l'entraînement)
    img_gray = img_original.convert('L')
    img_brute = Image.merge('RGB', (img_gray, img_gray, img_gray))
    
    mask = None  # Initialiser à None
    
    if mask_path.exists():
        mask = Image.open(mask_path)
        img_masked = apply_mask_to_image(img_brute, mask)
    else:
        st.warning("Masque non trouve, utilisation de l'image brute")
        img_masked = img_brute
    
    st.markdown("---")
    
    # Generation Grad-CAM
    st.subheader("Visualisations Grad-CAM")
    
    if st.button("Generer les heatmaps", type="primary"):
        with st.spinner("Generation en cours..."):
            tensor_brut = img_transform(img_brute).unsqueeze(0).to(device)
            tensor_masked = img_transform(img_masked).unsqueeze(0).to(device)
            
            # 1. Modele Brut sur Image Brute
            gradcam1 = GradCAM(model_brut, model_brut.layer4[-1])
            heatmap1, pred1, conf1 = gradcam1.generate(tensor_brut)
            gradcam1.remove_hooks()
            
            # 2. Modele Masque sur Image Masquee
            gradcam2 = GradCAM(model_masked, model_masked.layer4[-1])
            heatmap2, pred2, conf2 = gradcam2.generate(tensor_masked)
            gradcam2.remove_hooks()
            
            # 3. Modele Masque sur Image Brute (TEST CLE)
            gradcam3 = GradCAM(model_masked, model_masked.layer4[-1])
            heatmap3, pred3, conf3 = gradcam3.generate(tensor_brut)
            gradcam3.remove_hooks()
            
            # Overlays
            overlay1 = apply_heatmap_overlay(img_brute, heatmap1)
            overlay2 = apply_heatmap_overlay(img_brute, heatmap2, mask=mask)  # Heatmap limitée aux poumons
            overlay3 = apply_heatmap_overlay(img_brute, heatmap3)
            
            # =====================================================================
            # DIAGNOSTIC : Récupérer les probabilités complètes
            # =====================================================================
            with torch.no_grad():
                output1 = model_brut(tensor_brut)
                output2 = model_masked(tensor_masked)
                output3 = model_masked(tensor_brut)
                
                probs1 = torch.nn.functional.softmax(output1, dim=1)[0].cpu().numpy()
                probs2 = torch.nn.functional.softmax(output2, dim=1)[0].cpu().numpy()
                probs3 = torch.nn.functional.softmax(output3, dim=1)[0].cpu().numpy()
        
        # Verifier les predictions
        ground_truth = folder_name
        correct1 = is_prediction_correct(Config.CLASSES[pred1], ground_truth)
        correct2 = is_prediction_correct(Config.CLASSES[pred2], ground_truth)
        correct3 = is_prediction_correct(Config.CLASSES[pred3], ground_truth)
        
        # Compteur
        total_correct = sum([correct1, correct2, correct3])
        
        # =====================================================================
        # DIAGNOSTIC : Afficher les probabilités détaillées
        # =====================================================================
        with st.expander("🔧 Diagnostic - Probabilités détaillées", expanded=(total_correct == 0)):
            st.markdown("**Probabilités pour chaque classe (debug) :**")
            
            # Tableau des probabilités
            diag_data = []
            for i, cls_name in enumerate(Config.CLASSES):
                diag_data.append({
                    'Classe': cls_name,
                    'Index': i,
                    'Brut→Brut': f"{probs1[i]*100:.2f}%",
                    'Masqué→Masqué': f"{probs2[i]*100:.2f}%",
                    'Masqué→Brut': f"{probs3[i]*100:.2f}%",
                })
            
            st.dataframe(pd.DataFrame(diag_data), hide_index=True)
            
            st.markdown(f"""
            **Vérité terrain :** `{ground_truth}` (index attendu: {Config.CLASSES.index(ground_truth) if ground_truth in Config.CLASSES else 'N/A'})
            
            **Prédictions :**
            - Brut→Brut : index {pred1} → `{Config.CLASSES[pred1]}`
            - Masqué→Masqué : index {pred2} → `{Config.CLASSES[pred2]}`  
            - Masqué→Brut : index {pred3} → `{Config.CLASSES[pred3]}`
            
            **Ordre des classes dans Config.CLASSES :** `{Config.CLASSES}`
            """)
            
            # Alerte si toutes les prédictions sont identiques
            if pred1 == pred2 == pred3:
                st.error(f"""
                ⚠️ **ALERTE** : Les 3 modèles prédisent la même classe ({Config.CLASSES[pred1]}) !
                
                Causes possibles :
                1. **Ordre des classes différent** entre l'entraînement et le dashboard
                2. **Modèle dégénéré** (prédit toujours la même classe)
                3. **Taille d'image incorrecte** (actuellement 299x299)
                
                Vérifiez que l'ordre des classes dans les notebooks d'entraînement 
                correspond à : `{Config.CLASSES}`
                """)
        
        st.markdown("#### Resume des Predictions")
        
        cols = st.columns(4)
        with cols[0]:
            st.metric("Verite Terrain", ground_truth)
        with cols[1]:
            icon = "OK" if correct1 else "ERREUR"
            st.metric("Brut sur Brut", f"{icon}")
        with cols[2]:
            icon = "OK" if correct2 else "ERREUR"
            st.metric("Masque sur Masque", f"{icon}")
        with cols[3]:
            icon = "OK" if correct3 else "ERREUR"
            st.metric("Masque sur Brut", f"{icon}")
        
        st.progress(total_correct / 3)
        st.caption(f"**{total_correct}/3** predictions correctes")
        
        st.markdown("---")
        
        # Affichage images
        st.markdown("#### Images originales")
        cols = st.columns(3)
        
        with cols[0]:
            st.image(img_brute, caption="Image Brute", width='stretch')
        with cols[1]:
            st.image(img_masked, caption="Image Masquee", width='stretch')
        with cols[2]:
            st.image(img_brute, caption="Image Brute", width='stretch')
        
        # Affichage Grad-CAM
        st.markdown("#### Grad-CAM Heatmaps")
        st.caption("💡 La heatmap montre les zones que le modèle regarde pour faire sa prédiction (rouge = forte attention)")
        
        cols = st.columns(3)
        
        with cols[0]:
            st.markdown("**Modele BRUT sur Image BRUTE**")
            st.image(overlay1, width='stretch')
            if correct1:
                st.success(f"**{Config.CLASSES[pred1]}** ({conf1:.1%})")
            else:
                st.error(f"**{Config.CLASSES[pred1]}** ({conf1:.1%})")
        
        with cols[1]:
            st.markdown("**Modele MASQUE sur Image MASQUEE**")
            st.caption("Heatmap limitée aux poumons")
            st.image(overlay2, width='stretch')
            if correct2:
                st.success(f"**{Config.CLASSES[pred2]}** ({conf2:.1%})")
            else:
                st.error(f"**{Config.CLASSES[pred2]}** ({conf2:.1%})")
        
        with cols[2]:
            st.markdown("**Modele MASQUE sur Image BRUTE** (test cle)")
            st.image(overlay3, width='stretch')
            if correct3:
                st.success(f"**{Config.CLASSES[pred3]}** ({conf3:.1%})")
            else:
                st.error(f"**{Config.CLASSES[pred3]}** ({conf3:.1%})")
        
        st.markdown("---")
        
        # Interpretation
        st.subheader("Interpretation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            | Colonne | Ce qu'on teste |
            |---------|----------------|
            | **1. Brut sur Brut** | Où regarde le modèle standard ? |
            | **2. Masqué sur Masqué** | Le modèle entraîné sur poumons seuls |
            | **3. Masqué sur Brut** | **TEST CLÉ** : généralise-t-il ? |
            """)
        
        with col2:
            # Analyse des résultats
            if correct1 and correct2 and correct3:
                st.success("""
                ✅ **Les 3 modèles prédisent correctement.**
                
                Le modèle masqué généralise bien aux images brutes.
                """)
            elif correct1 and correct2 and not correct3:
                st.error("""
                ❌ **Le modèle masqué ne généralise PAS.**
                
                Il prédit bien sur images masquées mais échoue sur images brutes.
                → Il a appris des patterns spécifiques au masquage.
                """)
            elif correct1 and not correct2:
                st.warning("""
                ⚠️ **Le modèle masqué a des difficultés.**
                
                Le modèle brut réussit mais pas le masqué.
                → Les poumons seuls ne contiennent peut-être pas assez d'info.
                """)
            else:
                st.info("""
                🔍 **Résultats mitigés.**
                
                Testez d'autres images pour confirmer le pattern.
                """)
        
        # Conseils de lecture
        with st.expander("💡 Comment lire les heatmaps ?"):
            st.markdown("""
            ### Guide d'interprétation
            
            **Couleurs :**
            - 🔴 **Rouge/Orange** = Forte attention (le modèle regarde ici)
            - 🔵 **Bleu** = Faible attention
            
            **Ce qu'on veut voir :**
            - Attention dans les **zones pulmonaires** (là où sont les pathologies)
            - PAS d'attention sur les **bords**, **électrodes**, ou **marqueurs**
            
            **Signaux d'alerte :**
            - Attention concentrée sur les **contours du masque** → biais !
            - Attention sur les **coins de l'image** → artefacts d'équipement
            - Attention **hors des poumons** → le modèle "triche"
            
            **Bon signe :**
            - Les 3 colonnes montrent une attention similaire dans les poumons
            - Le modèle masqué (col. 2 et 3) ignore les zones hors-poumons
            """)
    
    # =========================================================================
    # SECTION SHAP - ANALYSE COMPLÉMENTAIRE
    # =========================================================================
    st.markdown("---")
    st.header("🔬 SHAP : Analyse Complémentaire")
    
    st.markdown("""
    En complément de Grad-CAM, nous avons exploré **SHAP** (SHapley Additive exPlanations), 
    une méthode d'interprétabilité basée sur la théorie des jeux.
    """)
    
    # Onglets pour organiser le contenu
    tab1, tab2, tab3, tab4 = st.tabs([
        "📖 Comprendre SHAP", 
        "⚖️ Grad-CAM vs SHAP", 
        "🖼️ Exemple Analysé",
        "⚠️ Limites & Perspectives"
    ])
    
    # --- Onglet 1 : Comprendre SHAP ---
    with tab1:
        st.subheader("Qu'est-ce que SHAP ?")
        
        st.markdown("""
        SHAP répond à une question différente de Grad-CAM :
        
        | Méthode | Question posée |
        |---------|----------------|
        | **Grad-CAM** | *"Où le modèle concentre-t-il son attention ?"* |
        | **SHAP** | *"Si je change ce pixel, combien la prédiction change-t-elle ?"* |
        
        ---
        
        ### 🎯 Analogie du détective
        
        Imagine un détective qui résout une enquête :
        
        **Approche Grad-CAM :**
        > *"Montre-moi les indices sur lesquels tu t'es le plus concentré."*
        
        Le détective montre les photos qu'il a le plus regardées.
        
        **Approche SHAP :**
        > *"Si je t'avais caché tel ou tel indice, aurais-tu quand même trouvé le coupable ?"*
        
        Le détective te dit quels indices étaient vraiment **indispensables** vs ceux qui 
        confirmaient juste ce qu'il savait déjà.
        
        ---
        
        ### 🔧 Comment SHAP fonctionne ?
        
        SHAP compare chaque pixel de l'image à un **baseline** (ensemble d'images de référence) :
        
        ```
        Pour chaque pixel :
            1. Remplacer ce pixel par sa valeur dans le baseline
            2. Refaire la prédiction
            3. Mesurer le changement de probabilité
            4. Répéter avec différentes combinaisons
            5. Calculer la "contribution marginale" du pixel
        ```
        
        **Résultat :** Une carte montrant combien chaque pixel **contribue** à la prédiction.
        """)
    
    # --- Onglet 2 : Comparaison ---
    with tab2:
        st.subheader("Grad-CAM vs SHAP : Deux regards complémentaires")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎨 Grad-CAM
            
            **Mesure :** Activation des neurones
            
            **Résolution :** Basse (zones larges)
            
            **Temps de calcul :** ~100 ms
            
            **Analogie :** Un projecteur qui éclaire les zones importantes
            
            **Force :** Visualisation intuitive et rapide
            
            **Limite :** Ne distingue pas contribution positive/négative
            """)
        
        with col2:
            st.markdown("""
            ### 📊 SHAP
            
            **Mesure :** Contribution marginale par pixel
            
            **Résolution :** Haute (pixel par pixel)
            
            **Temps de calcul :** ~2 minutes
            
            **Analogie :** Une balance qui pèse l'importance de chaque élément
            
            **Force :** Quantification précise des contributions
            
            **Limite :** Dépend du choix du baseline
            """)
        
        st.markdown("---")
        
        st.markdown("""
        ### 🤔 Pourquoi les résultats peuvent différer ?
        
        | Situation | Grad-CAM | SHAP |
        |-----------|----------|------|
        | Zone importante ET différente du baseline | 🔴 Rouge | 🔴 Points brillants |
        | Zone importante MAIS similaire au baseline | 🔴 Rouge | ⚫ Sombre |
        | Zone peu importante MAIS différente du baseline | 🔵 Bleu | 🔴 Points brillants |
        
        **Exemple concret :**
        
        Si les poumons de l'image testée ressemblent aux poumons du baseline, SHAP ne les 
        mettra pas en évidence (même s'ils sont importants !). Grad-CAM, lui, les colorera 
        en rouge car les neurones s'y activent fortement.
        
        > **C'est comme comparer deux CV :** Si les deux candidats ont un Master, le diplôme 
        > est **important** pour le poste, mais il ne **distingue** pas les candidats.
        """)
    
    # --- Onglet 3 : Exemple analysé ---
    with tab3:
        st.subheader("Exemple : Radiographie COVID analysée")
        
        # Chemins des images SHAP
        shap_comparison_path = Config.BASE_DIR / "figures" / "gradcam_vs_shap_comparison.png"
        shap_classes_path = Config.BASE_DIR / "figures" / "shap_example_covid.png"
        
        # Afficher la comparaison si disponible
        if shap_comparison_path.exists():
            st.image(str(shap_comparison_path), use_container_width=True)
            
            st.markdown("""
            ---
            ### 🔍 Interprétation de la comparaison
            
            **Image originale :** Radiographie thoracique classée COVID avec 100% de confiance.
            
            **Grad-CAM (centre) :**
            - Zones rouges concentrées dans les **deux poumons**
            - Forte activation sur les **opacités bilatérales** (signe typique du COVID)
            - Le modèle "regarde" les bonnes zones
            
            **SHAP (droite) :**
            - Points rouges plus **dispersés**
            - Activations dans les poumons ET dans le **contexte anatomique** (épaules, clavicules)
            - Certaines zones pulmonaires sont sombres (car similaires au baseline)
            
            ---
            
            ### 💡 Pourquoi cette différence ?
            
            La zone rouge Grad-CAM dans le poumon droit (gauche sur l'image) montre peu de 
            points SHAP. **Explication :**
            
            1. **Notre baseline** contient d'autres radios avec des poumons pathologiques
            2. Les opacités dans cette zone sont **similaires au baseline**
            3. SHAP mesure la **différence**, pas l'importance absolue
            4. Résultat : zone importante mais non distinctive → peu de signal SHAP
            
            > **Ce n'est pas une contradiction !** Les deux méthodes répondent à des questions 
            > différentes et sont complémentaires.
            """)
        else:
            st.info("""
            📁 **Images SHAP non disponibles**
            
            Pour générer les visualisations SHAP, exécutez le script dédié dans le notebook.
            Les images seront sauvegardées dans le dossier `figures/`.
            
            **Note :** Le calcul SHAP prend environ 2 minutes par image (vs 100ms pour Grad-CAM).
            """)
        
        # Afficher les SHAP par classe si disponible
        if shap_classes_path.exists():
            with st.expander("🔬 Voir les contributions SHAP par classe"):
                st.image(str(shap_classes_path), use_container_width=True)
                
                st.markdown("""
                Cette visualisation montre la contribution des pixels pour **chaque classe** :
                
                | Carte | Observation |
                |-------|-------------|
                | **SHAP: COVID** | Activations dans les zones pulmonaires centrales |
                | **SHAP: Lung_Opacity** | Pattern similaire (COVID produit des opacités) |
                | **SHAP: Normal** | Peu d'activations (image non compatible avec "normal") |
                | **SHAP: Viral Pneumonia** | Quelques activations communes aux pneumonies |
                
                La similarité entre COVID et Lung_Opacity explique pourquoi cette classe a 
                le recall le plus faible (87%) : les deux pathologies partagent des caractéristiques visuelles.
                """)
    
    # --- Onglet 4 : Limites et perspectives ---
    with tab4:
        st.subheader("Limites et Perspectives")
        
        st.markdown("""
        ### ⚠️ Limites de notre implémentation SHAP
        
        **1. Temps de calcul prohibitif**
        
        | Méthode | Temps par image | Usage possible |
        |---------|-----------------|----------------|
        | Grad-CAM | ~100 ms | ✅ Temps réel (dashboard) |
        | SHAP | ~2 minutes | ❌ Analyse ponctuelle uniquement |
        
        Pour cette raison, SHAP n'est pas disponible en temps réel dans ce dashboard.
        Nous présentons un **exemple pré-calculé** pour démontrer la faisabilité.
        
        ---
        
        **2. Dépendance au baseline**
        
        La qualité des résultats SHAP dépend fortement du **choix du baseline** (images de référence).
        
        | Notre approche | Limitation |
        |----------------|------------|
        | 8 images arbitraires (2 par classe) | Résultats variables, potentiellement bruités |
        
        ---
        
        ### 🚀 Perspectives d'amélioration
        
        **Optimisation du baseline :**
        
        Une piste d'amélioration serait d'utiliser des **images prototypes** plutôt qu'un 
        échantillon arbitraire :
        
        ```
        Approche actuelle          Approche optimisée
        ┌─────────────────┐        ┌─────────────────┐
        │ 2 images COVID  │        │ 1 prototype COVID│ ← Image la plus "typique"
        │ 2 images Lung_Op│   →    │ 1 prototype Lung │    de chaque classe
        │ 2 images Normal │        │ 1 prototype Norm │
        │ 2 images Viral  │        │ 1 prototype Viral│
        └─────────────────┘        └─────────────────┘
        ```
        
        **Comment définir un prototype ?**
        1. Extraire les features de toutes les images d'une classe
        2. Calculer le centre (centroïde) de ces features
        3. Sélectionner l'image réelle la plus proche du centre
        
        **Bénéfice attendu :** Résultats SHAP plus stables et cliniquement interprétables.
        
        ---
        
        ### 📋 Conclusion
        
        | Aspect | Évaluation |
        |--------|------------|
        | **Faisabilité technique** | ✅ Démontrée |
        | **Valeur ajoutée** | ✅ Complémentaire à Grad-CAM |
        | **Usage en production** | ❌ Trop lent pour temps réel |
        | **Usage clinique ponctuel** | ✅ Acceptable (2 min pour cas complexe) |
        
        > *"SHAP offre une granularité d'analyse supérieure à Grad-CAM, mais au prix d'un 
        > temps de calcul incompatible avec une utilisation temps réel. Dans un contexte 
        > clinique, cette latence serait acceptable pour l'analyse approfondie de cas 
        > difficiles, comme outil d'aide à la décision pour le radiologue."*
        """)


# ============================================================================
# PAGE: DOCUMENTATION
# ============================================================================

def render_documentation_page(doc_type: str):
    """Affiche la documentation"""
    
    if doc_type == "academic":
        docs_dir = Config.DOCS_DIR
        title = "Documentation Academique"
    else:
        docs_dir = Config.DOCS_AUTO_DIR
        title = "Documentation Auto-Generee"
    
    st.title(title)
    st.markdown("---")
    
    if not docs_dir.exists():
        st.warning(f"Repertoire {docs_dir} non trouve")
        
        if doc_type == "auto":
            st.info("""
            La documentation auto-generee est creee par les notebooks lors de leur execution.
            
            Executez les notebooks pour generer cette documentation.
            """)
        return
    
    docs = load_markdown_files(docs_dir)
    
    if not docs:
        st.warning(f"Aucun document markdown dans {docs_dir}/")
        
        if doc_type == "auto":
            results = load_all_results()
            if results:
                st.info(f"**Note** : {len(results)} resultat(s) JSON detecte(s)")
                for nb_name in results.keys():
                    st.write(f"- {nb_name}")
        return
    
    # Navigation dans sidebar
    st.sidebar.markdown(f"### {title}")
    
    doc_titles = [d['title'] for d in docs]
    selected = st.sidebar.radio(
        "Selectionner",
        range(len(docs)),
        format_func=lambda i: doc_titles[i],
        label_visibility="collapsed"
    )
    
    # Affichage
    doc = docs[selected]
    st.subheader(doc['title'])
    st.markdown("---")
    render_markdown_with_images(doc['content'], doc['path'])


# ============================================================================
# PAGE: A PROPOS
# ============================================================================

def render_about_page():
    """Page a propos"""
    
    st.title("A Propos")
    st.markdown("---")
    
    st.markdown("""
    ## Projet TFE - Travail de Fin d'Etudes
    
    ### Detection Automatique de Pathologies Pulmonaires par Deep Learning
    
    Ce projet a ete realise dans le cadre du **Master AI & Data Science** 
    de **DataScientest** (promotion 2024-25).
    
    ---
    
    ## Equipe
    
    | Membre | Role |
    |--------|------|
    | Benjamin | Data Science & ML |
    | Payam | Deep Learning & Vision |
    | Dominique | Architecture & Integration |
    
    ---
    
    ## Technologies Utilisees
    
    - **Python 3.12** : Langage principal
    - **PyTorch** : Framework Deep Learning
    - **Streamlit** : Dashboard interactif
    - **scikit-learn** : ML classique
    - **OpenCV** : Traitement d'images
    
    ---
    
    ## Structure du Projet
    
    ```
    TFE_V5/
    ├── notebooks/          # 8 notebooks du pipeline
    ├── modules/            # Code partage (config, export, cache)
    ├── models/             # Modeles entraines (.pth)
    ├── docs/               # Documentation academique
    ├── docs_auto/          # Documentation auto-generee
    ├── outputs/            # Sorties des notebooks
    └── app_dashboard.py    # Ce dashboard
    ```
    
    ---
    
    ## References
    
    - **Dataset** : [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
    - **ResNet** : He et al., "Deep Residual Learning for Image Recognition", 2015
    - **Grad-CAM** : Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks", 2017
    
    ---
    
    ## Contact
    
    Pour toute question sur ce projet, contactez l'equipe via DataScientest.
    """)
    
    st.markdown("---")
    st.caption("TFE Dashboard V5 - 2024-25")





# ============================================================================
# PAGE ANALYSE DES ERREURS - 3 SCENARIOS
# ============================================================================

def render_error_analysis_page():
    """Page d'analyse des erreurs avec comparaison 3 scénarios"""
    
    st.title("🔍 Analyse des Erreurs de Prédiction")
    st.markdown("Comparaison des 3 scénarios de validation")
    
    if not TORCH_AVAILABLE:
        st.error("PyTorch non disponible.")
        return
    
    # Chemins
    analysis_path = Config.BASE_DIR / "outputs" / "error_analysis.npz"
    print(Config.BASE_DIR)
    data_path = Config.DATASET_FILE
    
    if not analysis_path.exists():
        st.warning("⚠️ Fichier d'analyse non trouvé.")
        st.code("python generate_error_analysis.py", language="bash")
        return
    
    # Charger l'analyse
    @st.cache_data
    def load_error_analysis():
        a = np.load(analysis_path, allow_pickle=True)
        return dict(a)
    
    @st.cache_data
    def load_test_images():
        data = np.load(data_path)
        X_test = data['X_test']
        return X_test
    
    with st.spinner("Chargement..."):
        analysis = load_error_analysis()
        X_test = load_test_images()
    
    # Extraire données
    y_test = analysis['y_test']
    class_names = list(analysis['class_names'])
    error_indices = analysis['error_indices']
    
    # Charger les images masquées depuis error_analysis.npz si disponibles
    if 'X_test_masked_errors' in analysis:
        # Créer un mapping index -> image masquée
        X_masked_dict = {int(idx): analysis['X_test_masked_errors'][i] 
                        for i, idx in enumerate(error_indices)}
        X_test_masked = X_test.copy()  # Par défaut, copier les images brutes
        for idx, img in X_masked_dict.items():
            X_test_masked[idx] = img
    else:
        X_test_masked = X_test  # Fallback: pas de masques
    
    # Scénario A (référence)
    pred_A = analysis['predictions']
    conf_A = analysis['confidences']
    probs_A = analysis['all_probs']
    
    # Scénarios B et C (si disponibles)
    has_3_scenarios = 'predictions_B' in analysis
    
    if has_3_scenarios:
        pred_B = analysis['predictions_B']
        conf_B = analysis['confidences_B']
        probs_B = analysis['all_probs_B']
        pred_C = analysis['predictions_C']
        conf_C = analysis['confidences_C']
        probs_C = analysis['all_probs_C']
        acc_A = float(analysis.get('accuracy_A', (pred_A == y_test).mean() * 100))
        acc_B = float(analysis.get('accuracy_B', (pred_B == y_test).mean() * 100))
        acc_C = float(analysis.get('accuracy_C', (pred_C == y_test).mean() * 100))
    else:
        # Ancien format - un seul scénario
        pred_B = pred_C = pred_A
        conf_B = conf_C = conf_A
        probs_B = probs_C = probs_A
        acc_A = acc_B = acc_C = float(analysis.get('accuracy', (pred_A == y_test).mean() * 100))
    
    # Heatmaps
    hm_indices = analysis['heatmap_indices']
    if 'heatmap_data_A' in analysis:
        hm_A = {int(idx): analysis['heatmap_data_A'][i] for i, idx in enumerate(hm_indices)}
        hm_B = {int(idx): analysis['heatmap_data_B'][i] for i, idx in enumerate(hm_indices)}
        hm_C = {int(idx): analysis['heatmap_data_C'][i] for i, idx in enumerate(hm_indices)}
    else:
        # Ancien format
        hm_A = {int(idx): analysis['heatmap_data'][i] for i, idx in enumerate(hm_indices)}
        hm_B = hm_C = hm_A
    
    n_total = len(y_test)
    
    # Calculer les deltas pour l'interprétation
    delta_AB = acc_A - acc_B  # Différence brut vs masqué
    delta_BC = acc_B - acc_C  # Différence masqué cohérent vs incohérent
    
    # =========================================================================
    # SECTION PEDAGOGIQUE : Comprendre les 3 scénarios
    # =========================================================================
    
    st.markdown("---")
    
    with st.expander("📚 **Comprendre les 3 scénarios de validation** (cliquez pour développer)", expanded=False):
        st.markdown("""
        ### Pourquoi 3 scénarios ?
        
        Pour valider qu'un modèle de deep learning détecte réellement les **pathologies pulmonaires** 
        et non des **artefacts** (textes, équipements, bordures), nous comparons 3 configurations :
        """)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🅰️ Scénario A : Brut → Brut**
            
            *Modèle entraîné sur images complètes, 
            testé sur images complètes*
            
            → C'est notre **référence de performance**. 
            Le modèle voit tout : poumons + artefacts.
            """)
        
        with col2:
            st.markdown("""
            **🅱️ Scénario B : Masqué → Masqué**
            
            *Modèle entraîné sur poumons isolés, 
            testé sur poumons isolés*
            
            → Teste si le modèle peut apprendre 
            **uniquement** à partir des poumons.
            """)
        
        with col3:
            st.markdown("""
            **🅲 Scénario C : Masqué → Brut**
            
            *Modèle entraîné sur poumons isolés, 
            testé sur images complètes*
            
            → Révèle ce qui se passe quand le modèle 
            voit des zones **jamais apprises**.
            """)
        
        st.markdown("""
        ---
        ### Comment interpréter les résultats ?
        
        | Comparaison | Si écart faible | Si écart important |
        |-------------|-----------------|-------------------|
        | **A vs B** | Le masquage n'enlève pas d'info utile | Le modèle brut utilise peut-être des artefacts |
        | **B vs C** | Le modèle généralise bien | Le modèle est perturbé par les zones inconnues |
        """)
    
    # =========================================================================
    # METRIQUES AVEC INTERPRETATION AUTOMATIQUE
    # =========================================================================
    
    st.markdown("### 📊 Résultats des 3 Scénarios")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "🅰️ Brut → Brut", 
            f"{acc_A:.1f}%", 
            f"{(pred_A != y_test).sum()} erreurs",
            delta_color="off"
        )
        st.caption("Référence")
    
    with col2:
        delta_B = f"{-delta_AB:+.1f}%" if delta_AB != 0 else "="
        st.metric(
            "🅱️ Masqué → Masqué", 
            f"{acc_B:.1f}%", 
            delta_B,
            delta_color="inverse" if delta_AB > 0 else "normal"
        )
        st.caption(f"{(pred_B != y_test).sum()} erreurs")
    
    with col3:
        delta_C = f"{acc_C - acc_A:+.1f}%"
        st.metric(
            "🅲 Masqué → Brut", 
            f"{acc_C:.1f}%", 
            delta_C,
            delta_color="inverse"
        )
        st.caption(f"{(pred_C != y_test).sum()} erreurs")
    
    # =========================================================================
    # INTERPRETATION AUTOMATIQUE DES RESULTATS
    # =========================================================================
    
    st.markdown("### 🎯 Interprétation des résultats")
    
    # Analyse A vs B
    if delta_AB < 5:
        interpretation_AB = f"""
        ✅ **Écart A-B faible ({delta_AB:.1f}%)** : Le modèle masqué atteint une performance proche 
        du modèle brut. Cela suggère que les **informations diagnostiques sont bien dans les poumons**, 
        pas dans les artefacts environnants.
        """
        color_AB = "success"
    elif delta_AB < 15:
        interpretation_AB = f"""
        ⚠️ **Écart A-B modéré ({delta_AB:.1f}%)** : Le modèle masqué perd quelques points. 
        Cela peut indiquer que certains **indices contextuels** (mais pas forcément des biais) 
        aidaient le modèle brut.
        """
        color_AB = "warning"
    else:
        interpretation_AB = f"""
        🔴 **Écart A-B important ({delta_AB:.1f}%)** : Le modèle brut semble s'appuyer fortement 
        sur des éléments **hors des poumons**. Risque de biais d'apprentissage.
        """
        color_AB = "error"
    
    # Analyse B vs C
    if delta_BC > 40:
        interpretation_BC = f"""
        ✅ **Chute massive B→C ({delta_BC:.1f}%)** : Le modèle masqué est **complètement perturbé** 
        quand il voit des zones qu'il n'a jamais apprises (bordures, textes, équipements). 
        
        **C'est la preuve que le modèle masqué a bien appris UNIQUEMENT les features pulmonaires.**
        
        Le Grad-CAM du scénario C montre souvent que le modèle "regarde" des zones hors des poumons 
        — des pixels qu'il n'a jamais vus à l'entraînement et qui créent des activations aberrantes.
        """
        color_BC = "success"
    elif delta_BC > 20:
        interpretation_BC = f"""
        ⚠️ **Chute significative B→C ({delta_BC:.1f}%)** : Le modèle masqué est perturbé par 
        les zones non masquées, mais conserve une partie de sa capacité.
        """
        color_BC = "warning"
    else:
        interpretation_BC = f"""
        🤔 **Écart B-C faible ({delta_BC:.1f}%)** : Le modèle masqué généralise étonnamment bien 
        aux images brutes. À investiguer.
        """
        color_BC = "info"
    
    col1, col2 = st.columns(2)
    
    with col1:
        if color_AB == "success":
            st.success(interpretation_AB)
        elif color_AB == "warning":
            st.warning(interpretation_AB)
        else:
            st.error(interpretation_AB)
    
    with col2:
        if color_BC == "success":
            st.success(interpretation_BC)
        elif color_BC == "warning":
            st.warning(interpretation_BC)
        else:
            st.info(interpretation_BC)
    
    # =========================================================================
    # CONCLUSION POUR LA THESE
    # =========================================================================
    
    st.markdown("### 📝 Implications pour le déploiement clinique")
    
    st.info(f"""
    **Basé sur ces résultats ({n_total} images de test) :**
    
    1. **Modèle brut (A)** : {acc_A:.1f}% d'accuracy — performant mais potentiellement sensible aux artefacts d'acquisition
    
    2. **Modèle masqué (B)** : {acc_B:.1f}% d'accuracy — plus "propre" scientifiquement car il ne voit que les poumons
    
    3. **⚠️ Attention** : Si on utilise le modèle masqué, il **faut impérativement** appliquer le masquage 
       aux nouvelles images avant prédiction (sinon {acc_C:.1f}% d'accuracy = inutilisable)
    """)
    
    st.markdown("---")
    
    # Onglets
    tab1, tab2, tab3 = st.tabs(["📊 Vue d'ensemble", "🔬 Analyse 3 Scénarios", "⚠️ Cas Critiques"])
    
    # TAB 1
    with tab1:
        st.markdown("""
        > **Vue d'ensemble des erreurs** : Cette section montre la distribution globale des erreurs 
        > et les confusions les plus fréquentes pour identifier les faiblesses du modèle.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            error_by_true = {}
            for idx in error_indices:
                c = class_names[y_test[idx]]
                error_by_true[c] = error_by_true.get(c, 0) + 1
            
            fig = go.Figure(data=[go.Bar(x=list(error_by_true.keys()), y=list(error_by_true.values()), marker_color='indianred')])
            fig.update_layout(title="Erreurs par Vraie Classe", height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = go.Figure(data=[go.Bar(
                x=['A: Brut→Brut', 'B: Masqué→Masqué', 'C: Masqué→Brut'],
                y=[acc_A, acc_B, acc_C],
                marker_color=['#2ecc71', '#3498db', '#e74c3c'],
                text=[f"{acc_A:.1f}%", f"{acc_B:.1f}%", f"{acc_C:.1f}%"],
                textposition='auto'
            )])
            fig.update_layout(title="Accuracy par Scénario", height=350, yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True)
        
        # Top confusions
        st.subheader("Top Confusions (Scénario A)")
        confusion_pairs = {}
        for idx in np.where(pred_A != y_test)[0]:
            pair = f"{class_names[y_test[idx]]} → {class_names[pred_A[idx]]}"
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
        
        sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:10]
        df = pd.DataFrame(sorted_pairs, columns=["Confusion", "Count"])
        st.dataframe(df, use_container_width=True, hide_index=True)
    
    # TAB 2: Visualisation 3 scénarios
    with tab2:
        st.subheader("Visualisation Comparative")
        
        with st.expander("🔍 Comment lire ces visualisations ?", expanded=False):
            st.markdown("""
            **Pour chaque image, vous voyez 6 vues :**
            
            | Ligne | A (Brut→Brut) | B (Masqué→Masqué) | C (Masqué→Brut) |
            |-------|---------------|-------------------|-----------------|
            | **Haut** | Radio originale | Radio masquée (poumons isolés) | Radio originale |
            | **Bas** | Grad-CAM modèle brut | Grad-CAM modèle masqué | Grad-CAM modèle masqué |
            
            **Comment lire le Grad-CAM :**
            - 🔴 **Rouge/Jaune** = Zones que le modèle regarde fortement pour décider
            - 🔵 **Bleu** = Zones peu importantes pour la décision
            
            **Ce qu'il faut observer :**
            - **Scénario B** : Le modèle devrait regarder les poumons (zones pathologiques)
            - **Scénario C** : Si le modèle regarde **hors des poumons** → il est perturbé par des pixels jamais appris
            """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            filter_true = st.selectbox("Vraie classe", ["Toutes"] + class_names, key="ft2")
        with col2:
            filter_scenario = st.selectbox("Erreur dans", ["Tous", "A seulement", "B seulement", "C seulement"])
        with col3:
            sort_by = st.selectbox("Trier", ["Confiance A ↓", "Confiance A ↑", "Index"], key="sb2")
        
        filtered = list(error_indices)
        
        if filter_true != "Toutes":
            idx = class_names.index(filter_true)
            filtered = [i for i in filtered if y_test[i] == idx]
        
        if filter_scenario == "A seulement":
            filtered = [i for i in filtered if pred_A[i] != y_test[i] and pred_B[i] == y_test[i]]
        elif filter_scenario == "B seulement":
            filtered = [i for i in filtered if pred_B[i] != y_test[i] and pred_A[i] == y_test[i]]
        elif filter_scenario == "C seulement":
            filtered = [i for i in filtered if pred_C[i] != y_test[i] and pred_A[i] == y_test[i] and pred_B[i] == y_test[i]]
        
        if sort_by == "Confiance A ↓":
            filtered = sorted(filtered, key=lambda i: conf_A[i], reverse=True)
        elif sort_by == "Confiance A ↑":
            filtered = sorted(filtered, key=lambda i: conf_A[i])
        
        st.info(f"{len(filtered)} images")
        
        per_page = 3
        n_pages = max(1, (len(filtered) + per_page - 1) // per_page)
        page = st.slider("Page", 1, n_pages, 1, key="p2") if n_pages > 1 else 1
        page_items = filtered[(page-1)*per_page : page*per_page]
        
        for idx in page_items:
            true_c = class_names[y_test[idx]]
            
            st.markdown(f"### Image #{idx} - Vraie classe: **{true_c}**")
            
            # Status
            status_A = "✅" if pred_A[idx] == y_test[idx] else "❌"
            status_B = "✅" if pred_B[idx] == y_test[idx] else "❌"
            status_C = "✅" if pred_C[idx] == y_test[idx] else "❌"
            
            cols = st.columns(3)
            cols[0].markdown(f"**A: Brut→Brut** {status_A}")
            cols[0].markdown(f"{class_names[pred_A[idx]]} ({conf_A[idx]*100:.0f}%)")
            cols[1].markdown(f"**B: Masqué→Masqué** {status_B}")
            cols[1].markdown(f"{class_names[pred_B[idx]]} ({conf_B[idx]*100:.0f}%)")
            cols[2].markdown(f"**C: Masqué→Brut** {status_C}")
            cols[2].markdown(f"{class_names[pred_C[idx]]} ({conf_C[idx]*100:.0f}%)")
            
            img_brut = X_test[idx]
            img_masked = X_test_masked[idx]
            
            def make_overlay(img, hm_data):
                hm = hm_data.astype(np.float32) / 255.0
                hm_r = cv2.resize(hm, (img.shape[1], img.shape[0]))
                img_rgb = (np.stack([img]*3, -1) * 255).astype(np.uint8)
                hm_c = cv2.applyColorMap((hm_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
                hm_c = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
                return (img_rgb * 0.5 + hm_c * 0.5).astype(np.uint8)
            
            fig, axes = plt.subplots(2, 3, figsize=(12, 7))
            
            # Ligne 1: Images
            axes[0, 0].imshow(img_brut, cmap='gray')
            axes[0, 0].set_title("A: Image Brute", fontsize=10)
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(img_masked, cmap='gray')
            axes[0, 1].set_title("B: Image Masquée", fontsize=10)
            axes[0, 1].axis('off')
            
            axes[0, 2].imshow(img_brut, cmap='gray')
            axes[0, 2].set_title("C: Image Brute (modèle masqué)", fontsize=10)
            axes[0, 2].axis('off')
            
            # Ligne 2: Grad-CAM
            if idx in hm_A:
                axes[1, 0].imshow(make_overlay(img_brut, hm_A[idx]))
                axes[1, 0].set_title(f"Grad-CAM A", fontsize=10)
            else:
                axes[1, 0].imshow(img_brut, cmap='gray')
            axes[1, 0].axis('off')
            
            if idx in hm_B:
                axes[1, 1].imshow(make_overlay(img_masked, hm_B[idx]))
                axes[1, 1].set_title(f"Grad-CAM B", fontsize=10)
            else:
                axes[1, 1].imshow(img_masked, cmap='gray')
            axes[1, 1].axis('off')
            
            if idx in hm_C:
                axes[1, 2].imshow(make_overlay(img_brut, hm_C[idx]))
                axes[1, 2].set_title(f"Grad-CAM C", fontsize=10)
            else:
                axes[1, 2].imshow(img_brut, cmap='gray')
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            with st.expander("Probabilités détaillées"):
                prob_df = pd.DataFrame({
                    'Classe': class_names,
                    'A (%)': [f"{p*100:.1f}" for p in probs_A[idx]],
                    'B (%)': [f"{p*100:.1f}" for p in probs_B[idx]],
                    'C (%)': [f"{p*100:.1f}" for p in probs_C[idx]],
                })
                st.dataframe(prob_df, hide_index=True, use_container_width=True)
            
            # Interprétation contextuelle de ce cas
            with st.expander("💡 Interprétation de ce cas"):
                true_class = class_names[y_test[idx]]
                
                # Cas où A et B OK mais C KO
                if status_A == "✅" and status_B == "✅" and status_C == "❌":
                    st.success(f"""
                    **Cas typique de "distribution shift"** 
                    
                    Les deux modèles (brut et masqué) identifient correctement cette radio comme **{true_class}** 
                    quand ils voient les données qu'ils ont apprises.
                    
                    Mais le modèle masqué, confronté à une image brute (scénario C), prédit **{class_names[pred_C[idx]]}** 
                    car il voit des zones qu'il n'a jamais apprises (textes, bordures, équipements). 
                    Ces pixels inconnus créent des **activations aberrantes** qui perturbent la décision.
                    
                    👉 Le Grad-CAM C montre souvent que l'attention se porte sur des zones **hors des poumons**.
                    """)
                
                # Cas où A OK mais B et C KO
                elif status_A == "✅" and status_B == "❌":
                    st.warning(f"""
                    **Le modèle brut réussit, le modèle masqué échoue**
                    
                    Le modèle brut identifie correctement **{true_class}**, mais le modèle masqué 
                    prédit **{class_names[pred_B[idx]]}**.
                    
                    Hypothèses possibles :
                    - Le modèle brut utilise des **indices contextuels** (pas forcément des biais) que le masquage enlève
                    - Cette pathologie a des signes subtils que le masquage peut altérer
                    - Le masque lui-même peut couper certaines zones diagnostiques
                    
                    👉 Comparez les Grad-CAM A et B pour voir où chaque modèle regarde.
                    """)
                
                # Cas où B OK mais A KO
                elif status_A == "❌" and status_B == "✅":
                    st.info(f"""
                    **Le modèle masqué réussit, le modèle brut échoue**
                    
                    Cas intéressant : le modèle masqué identifie correctement **{true_class}** 
                    alors que le modèle brut prédit **{class_names[pred_A[idx]]}**.
                    
                    Cela suggère que le modèle brut est **distrait par des artefacts** qui l'induisent en erreur, 
                    tandis que le modèle masqué, focalisé sur les poumons, fait le bon diagnostic.
                    
                    👉 C'est un argument en faveur du modèle masqué pour sa robustesse.
                    """)
                
                # Tous faux
                elif status_A == "❌" and status_B == "❌" and status_C == "❌":
                    st.error(f"""
                    **Cas difficile : tous les scénarios échouent**
                    
                    Aucun modèle n'identifie correctement cette radio comme **{true_class}**.
                    
                    Cela peut indiquer :
                    - Un cas **atypique** ou **ambivalent** difficile à classifier
                    - Des signes radiologiques subtils ou inhabituels
                    - Possiblement une erreur d'étiquetage dans le dataset ?
                    
                    👉 Ce type de cas mérite une revue par un expert médical.
                    """)
                
                else:
                    # Autres combinaisons
                    st.markdown(f"""
                    **Analyse du cas :**
                    - Vraie classe : **{true_class}**
                    - A prédit : {class_names[pred_A[idx]]} ({status_A})
                    - B prédit : {class_names[pred_B[idx]]} ({status_B})
                    - C prédit : {class_names[pred_C[idx]]} ({status_C})
                    """)
            
            st.markdown("---")
    
    # TAB 3: Cas critiques - VERSION PEDAGOGIQUE
    with tab3:
        st.markdown("""
        ## 🎯 Pourquoi analyser les cas critiques ?
        
        Les erreurs ne se valent pas toutes. Certaines révèlent des **failles importantes** du modèle 
        qu'il faut comprendre avant un déploiement clinique. Voici les deux types de cas les plus instructifs :
        """)
        
        # =====================================================================
        # SECTION 1: Erreurs Haute Confiance
        # =====================================================================
        st.markdown("---")
        st.markdown("""
        ### 🔴 Erreurs à Haute Confiance : "Sûr de lui, mais dans l'erreur"
        
        **Qu'est-ce que c'est ?** Le modèle prédit une classe avec 95-100% de confiance... 
        mais c'est la mauvaise réponse.
        
        **Pourquoi c'est grave ?** En médecine, un diagnostic affirmé avec certitude mais erroné 
        est plus dangereux qu'une hésitation. Le médecin pourrait faire confiance aveuglément au modèle.
        
        **Ce qu'on cherche à comprendre :** Qu'est-ce qui a "trompé" le modèle ? 
        Y a-t-il un pattern visuel récurrent ?
        """)
        
        # Calculer les erreurs haute confiance
        high_conf_errors = sorted(np.where(pred_A != y_test)[0], key=lambda i: conf_A[i], reverse=True)
        
        if len(high_conf_errors) > 0:
            # Afficher 2 exemples visuels
            st.markdown("#### 📸 Exemples concrets")
            
            n_examples = min(2, len(high_conf_errors))
            cols = st.columns(n_examples)
            
            for i, idx in enumerate(high_conf_errors[:n_examples]):
                with cols[i]:
                    true_c = class_names[y_test[idx]]
                    pred_c = class_names[pred_A[idx]]
                    conf = conf_A[idx]
                    
                    st.markdown(f"**Image #{idx}**")
                    st.markdown(f"🏷️ Vraie classe : **{true_c}**")
                    st.markdown(f"❌ Prédit : **{pred_c}** ({conf*100:.0f}%)")
                    
                    # Afficher image + Grad-CAM
                    img = X_test[idx]
                    
                    if idx in hm_A:
                        def make_overlay_local(img, hm_data):
                            hm = hm_data.astype(np.float32) / 255.0
                            hm_r = cv2.resize(hm, (img.shape[1], img.shape[0]))
                            img_rgb = (np.stack([img]*3, -1) * 255).astype(np.uint8)
                            hm_c = cv2.applyColorMap((hm_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
                            hm_c = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
                            return (img_rgb * 0.5 + hm_c * 0.5).astype(np.uint8)
                        
                        fig_ex, axes_ex = plt.subplots(1, 2, figsize=(6, 3))
                        axes_ex[0].imshow(img, cmap='gray')
                        axes_ex[0].set_title("Radio", fontsize=9)
                        axes_ex[0].axis('off')
                        axes_ex[1].imshow(make_overlay_local(img, hm_A[idx]))
                        axes_ex[1].set_title("Où regarde le modèle", fontsize=9)
                        axes_ex[1].axis('off')
                        plt.tight_layout()
                        st.pyplot(fig_ex)
                        plt.close()
                    else:
                        st.image(img, use_container_width=True)
                    
                    st.caption(f"💡 Le modèle était certain à {conf*100:.0f}% que c'était {pred_c}")
            
            # Liste des autres
            with st.expander(f"📋 Voir les {min(10, len(high_conf_errors))} erreurs les plus confiantes"):
                for idx in high_conf_errors[:10]:
                    st.markdown(f"- **#{idx}** : {class_names[y_test[idx]]} → {class_names[pred_A[idx]]} ({conf_A[idx]*100:.0f}%)")
        
        # =====================================================================
        # SECTION 2: Divergences entre Scénarios
        # =====================================================================
        st.markdown("---")
        st.markdown("""
        ### 🔄 Divergences entre Scénarios : "Les modèles ne sont pas d'accord"
        
        **Qu'est-ce que c'est ?** Le modèle brut (A) et le modèle masqué (B/C) donnent des prédictions différentes.
        
        **Pourquoi c'est important ?** 
        - Si **A ✅ mais B/C ❌** : Le modèle brut utilise peut-être des *raccourcis visuels* 
          (textes, bordures, équipements) que le modèle masqué n'a pas appris.
        - Si **A ❌ mais B ✅** : Le modèle masqué, entraîné "proprement" sur les poumons uniquement, 
          a appris des features plus robustes.
        
        **Ce que ça révèle :** Les divergences exposent les **biais d'apprentissage**.
        """)
        
        # Calculer les divergences
        divergent_cases = [i for i in range(len(y_test)) 
                         if (pred_A[i] == y_test[i]) != (pred_B[i] == y_test[i]) or
                            (pred_A[i] == y_test[i]) != (pred_C[i] == y_test[i])]
        
        # Catégoriser
        a_ok_bc_ko = [i for i in divergent_cases if pred_A[i] == y_test[i] and (pred_B[i] != y_test[i] or pred_C[i] != y_test[i])]
        a_ko_b_ok = [i for i in divergent_cases if pred_A[i] != y_test[i] and pred_B[i] == y_test[i]]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            **🟢 A correct, B/C faux** ({len(a_ok_bc_ko)} cas)
            
            *Le modèle brut "triche" peut-être avec des artefacts*
            """)
        
        with col2:
            st.markdown(f"""
            **🔵 A faux, B correct** ({len(a_ko_b_ok)} cas)
            
            *Le modèle masqué a appris des features plus robustes*
            """)
        
        if len(divergent_cases) > 0:
            st.markdown("#### 📸 Exemple de divergence")
            
            # Prendre le premier cas divergent
            ex_idx = divergent_cases[0]
            true_c = class_names[y_test[ex_idx]]
            
            sA = "✅ Correct" if pred_A[ex_idx] == y_test[ex_idx] else f"❌ {class_names[pred_A[ex_idx]]}"
            sB = "✅ Correct" if pred_B[ex_idx] == y_test[ex_idx] else f"❌ {class_names[pred_B[ex_idx]]}"
            sC = "✅ Correct" if pred_C[ex_idx] == y_test[ex_idx] else f"❌ {class_names[pred_C[ex_idx]]}"
            
            st.markdown(f"**Image #{ex_idx}** - Vraie classe : **{true_c}**")
            
            cols = st.columns(3)
            cols[0].markdown(f"**A (Brut→Brut)**\n{sA}")
            cols[1].markdown(f"**B (Masqué→Masqué)**\n{sB}")
            cols[2].markdown(f"**C (Masqué→Brut)**\n{sC}")
            
            # Images comparatives
            img_brut = X_test[ex_idx]
            img_masked = X_test_masked[ex_idx]
            
            def make_overlay_div(img, hm_data):
                hm = hm_data.astype(np.float32) / 255.0
                hm_r = cv2.resize(hm, (img.shape[1], img.shape[0]))
                img_rgb = (np.stack([img]*3, -1) * 255).astype(np.uint8)
                hm_c = cv2.applyColorMap((hm_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
                hm_c = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
                return (img_rgb * 0.5 + hm_c * 0.5).astype(np.uint8)
            
            fig_div, axes_div = plt.subplots(1, 3, figsize=(12, 4))
            
            if ex_idx in hm_A:
                axes_div[0].imshow(make_overlay_div(img_brut, hm_A[ex_idx]))
            else:
                axes_div[0].imshow(img_brut, cmap='gray')
            axes_div[0].set_title(f"A: {sA.split()[0]}", fontsize=10)
            axes_div[0].axis('off')
            
            if ex_idx in hm_B:
                axes_div[1].imshow(make_overlay_div(img_masked, hm_B[ex_idx]))
            else:
                axes_div[1].imshow(img_masked, cmap='gray')
            axes_div[1].set_title(f"B: {sB.split()[0]}", fontsize=10)
            axes_div[1].axis('off')
            
            if ex_idx in hm_C:
                axes_div[2].imshow(make_overlay_div(img_brut, hm_C[ex_idx]))
            else:
                axes_div[2].imshow(img_brut, cmap='gray')
            axes_div[2].set_title(f"C: {sC.split()[0]}", fontsize=10)
            axes_div[2].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig_div)
            plt.close()
            
            st.markdown("""
            💡 **Comment lire cette comparaison ?**
            - Les zones **rouges/jaunes** montrent où le modèle "regarde" pour décider
            - Si A regarde les bords mais B regarde les poumons → A utilise des artefacts
            - Comparez les zones d'attention entre les 3 scénarios
            """)
            
            # Liste des autres divergences
            with st.expander(f"📋 Voir tous les cas divergents ({len(divergent_cases)})"):
                for idx in divergent_cases[:15]:
                    sA = "✅" if pred_A[idx] == y_test[idx] else "❌"
                    sB = "✅" if pred_B[idx] == y_test[idx] else "❌"
                    sC = "✅" if pred_C[idx] == y_test[idx] else "❌"
                    st.markdown(f"- **#{idx}** : A{sA} B{sB} C{sC} ({class_names[y_test[idx]]})")
        
        # =====================================================================
        # SECTION 3: Explorateur individuel
        # =====================================================================
        st.markdown("---")
        st.markdown("""
        ### 🔎 Explorer un cas précis
        
        Entrez l'index d'une image pour l'analyser en détail avec les 3 scénarios.
        """)
        
        default_idx = int(high_conf_errors[0]) if len(high_conf_errors) > 0 else 0
        exam_idx = st.number_input("Index de l'image", 0, len(y_test)-1, default_idx, key="ex3")
        
        true_c = class_names[y_test[exam_idx]]
        st.markdown(f"**Vraie classe : {true_c}**")
        
        cols = st.columns(3)
        
        for i, (name, pred, conf, color) in enumerate([
            ("A: Brut→Brut", pred_A[exam_idx], conf_A[exam_idx], "#2ecc71"),
            ("B: Masqué→Masqué", pred_B[exam_idx], conf_B[exam_idx], "#3498db"),
            ("C: Masqué→Brut", pred_C[exam_idx], conf_C[exam_idx], "#e74c3c")
        ]):
            is_correct = pred == y_test[exam_idx]
            status = "✅" if is_correct else "❌"
            pred_class = class_names[pred]
            
            with cols[i]:
                st.markdown(f"**{name}**")
                if is_correct:
                    st.success(f"**{pred_class}** ({conf*100:.0f}%)")
                else:
                    st.error(f"**{pred_class}** ({conf*100:.0f}%)")
        
        # Explication du cas
        status_A = pred_A[exam_idx] == y_test[exam_idx]
        status_B = pred_B[exam_idx] == y_test[exam_idx]
        status_C = pred_C[exam_idx] == y_test[exam_idx]
        
        if status_A and status_B and not status_C:
            st.info(f"""
            💡 **Cas typique de "distribution shift"** : Les modèles A et B trouvent la bonne réponse ({true_c}), 
            mais le modèle masqué sur image brute (C) est perturbé par les zones hors-poumons qu'il n'a jamais apprises.
            """)
        elif not status_A and not status_B and not status_C:
            st.warning(f"""
            ⚠️ **Cas difficile** : Aucun modèle ne trouve la vraie classe ({true_c}). 
            Cela peut indiquer un cas atypique, des signes subtils, ou une erreur d'étiquetage.
            """)
        elif status_A and not status_B:
            st.warning(f"""
            🤔 **Le modèle masqué échoue** : Le modèle brut trouve {true_c}, mais pas le modèle masqué. 
            Le masquage a peut-être enlevé des indices diagnostiques utiles.
            """)
        elif not status_A and status_B:
            st.success(f"""
            ✨ **Le modèle masqué réussit** : Le modèle masqué trouve {true_c} alors que le brut se trompe. 
            Le modèle brut était peut-être distrait par des artefacts.
            """)
        
        # Graphique des probabilités avec explication
        st.markdown("#### 📊 Ce que chaque modèle \"pense\" de cette image")
        
        st.markdown(f"""
        > Chaque barre représente la **probabilité** (0-100%) que le modèle attribue à chaque classe.
        > Plus la barre est haute, plus le modèle est convaincu que l'image appartient à cette classe.
        > 
        > **La vraie réponse est : {true_c}** — un bon modèle devrait avoir une barre haute pour cette classe.
        """)
        
        # Créer le graphique avec annotation de la vraie classe
        fig = go.Figure()
        fig.add_trace(go.Bar(name='A: Brut→Brut', x=class_names, y=probs_A[exam_idx]*100, marker_color='#2ecc71'))
        fig.add_trace(go.Bar(name='B: Masqué→Masqué', x=class_names, y=probs_B[exam_idx]*100, marker_color='#3498db'))
        fig.add_trace(go.Bar(name='C: Masqué→Brut', x=class_names, y=probs_C[exam_idx]*100, marker_color='#e74c3c'))
        
        # Ajouter une annotation pour la vraie classe
        true_class_idx = list(class_names).index(true_c)
        fig.add_vline(x=true_class_idx, line_dash="dash", line_color="gold", line_width=3)
        fig.add_annotation(
            x=true_class_idx, y=105,
            text=f"⭐ Vraie classe",
            showarrow=False,
            font=dict(size=12, color="gold"),
            bgcolor="rgba(0,0,0,0.7)"
        )
        
        fig.update_layout(
            barmode='group', 
            title=f"Quelle classe chaque modèle prédit-il ?",
            yaxis_title="Confiance du modèle (%)", 
            xaxis_title="Classes possibles",
            height=400,
            yaxis_range=[0, 115],
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Explication textuelle du graphique
        pred_A_class = class_names[pred_A[exam_idx]]
        pred_B_class = class_names[pred_B[exam_idx]]
        pred_C_class = class_names[pred_C[exam_idx]]
        
        with st.expander("💡 Comment lire ce graphique ?"):
            st.markdown(f"""
            **Ce graphique montre les "votes" de chaque modèle pour chaque classe :**
            
            | Modèle | Vote principal | Confiance | Verdict |
            |--------|----------------|-----------|---------|
            | 🟢 **A** (Brut→Brut) | {pred_A_class} | {conf_A[exam_idx]*100:.0f}% | {"✅ Correct" if status_A else "❌ Faux"} |
            | 🔵 **B** (Masqué→Masqué) | {pred_B_class} | {conf_B[exam_idx]*100:.0f}% | {"✅ Correct" if status_B else "❌ Faux"} |
            | 🔴 **C** (Masqué→Brut) | {pred_C_class} | {conf_C[exam_idx]*100:.0f}% | {"✅ Correct" if status_C else "❌ Faux"} |
            
            **La bonne réponse est : {true_c}** (marquée par la ligne dorée ⭐)
            
            ---
            
            **Interprétation :**
            - Si les barres vertes (A) et bleues (B) sont hautes sur **{true_c}** → Les deux modèles ont appris correctement
            - Si seule la barre rouge (C) est ailleurs → Le modèle masqué est perturbé par les zones hors-poumons
            - Si A et B votent différemment → Le masquage change la perception du modèle
            """)
        
        # Images Grad-CAM
        if exam_idx in hm_A:
            st.markdown("#### Zones d'attention (Grad-CAM)")
            
            img_brut = X_test[exam_idx]
            img_masked = X_test_masked[exam_idx]
            
            def make_overlay_exam(img, hm_data):
                hm = hm_data.astype(np.float32) / 255.0
                hm_r = cv2.resize(hm, (img.shape[1], img.shape[0]))
                img_rgb = (np.stack([img]*3, -1) * 255).astype(np.uint8)
                hm_c = cv2.applyColorMap((hm_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
                hm_c = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
                return (img_rgb * 0.5 + hm_c * 0.5).astype(np.uint8)
            
            fig_exam, axes_exam = plt.subplots(1, 3, figsize=(12, 4))
            
            axes_exam[0].imshow(make_overlay_exam(img_brut, hm_A[exam_idx]))
            axes_exam[0].set_title("A: Modèle brut sur image brute", fontsize=10)
            axes_exam[0].axis('off')
            
            axes_exam[1].imshow(make_overlay_exam(img_masked, hm_B[exam_idx]))
            axes_exam[1].set_title("B: Modèle masqué sur image masquée", fontsize=10)
            axes_exam[1].axis('off')
            
            axes_exam[2].imshow(make_overlay_exam(img_brut, hm_C[exam_idx]))
            axes_exam[2].set_title("C: Modèle masqué sur image brute", fontsize=10)
            axes_exam[2].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig_exam)
            plt.close()


# ============================================================================
# PAGE AUGMENTATION DES DONNEES
# ============================================================================

def render_augmentation_page():
    """
    Page pédagogique sur l'augmentation des données.
    Explique la différence entre augmentation et pré-traitement,
    présente les résultats expérimentaux et les choix retenus.
    """
    st.title("🔄 Augmentation des Données")
    
    st.markdown("""
    > **L'augmentation des données** est une technique qui consiste à créer des variations 
    > artificielles des images d'entraînement pour améliorer la capacité du modèle à généraliser.
    """)
    
    # =========================================================================
    # SECTION 1 : Pourquoi augmenter ?
    # =========================================================================
    st.header("1. Pourquoi augmenter les données ?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 Le problème : l'overfitting
        
        Un modèle qui "apprend par cœur" les images d'entraînement 
        au lieu d'apprendre les vrais patterns médicaux.
        
        **Symptômes :**
        - Excellente performance sur les données d'entraînement
        - Mauvaise performance sur de nouvelles images
        - Le modèle ne généralise pas
        """)
    
    with col2:
        st.markdown("""
        ### ✅ La solution : l'augmentation
        
        Montrer des **variations réalistes** au modèle pendant 
        l'entraînement pour qu'il apprenne à reconnaître 
        les pathologies sous différentes conditions.
        
        **Bénéfices :**
        - Meilleure généralisation
        - Robustesse aux variations
        - Réduction de l'overfitting
        """)
    
    # Analogie simple
    with st.expander("💡 Analogie : Apprendre à reconnaître un chat"):
        st.markdown("""
        Imaginez qu'on vous montre **100 photos du même chat** sous le même angle.
        
        Vous apprendrez à reconnaître **ce chat spécifique**, mais pas les chats en général.
        
        Si on vous montre ce même chat sous **différents angles, éclairages, distances**... 
        vous apprendrez à reconnaître **un chat, peu importe les conditions**.
        
        C'est exactement ce que fait l'augmentation pour notre modèle ! 🐱
        """)
    
    st.markdown("---")
    
    # =========================================================================
    # SECTION 2 : Augmentation vs Pré-traitement
    # =========================================================================
    st.header("2. ⚠️ Distinction cruciale : Augmentation vs Pré-traitement")
    
    st.warning("""
    **Cette distinction est essentielle pour le déploiement clinique !**
    
    Confondre les deux peut rendre un modèle inutilisable en production.
    """)
    
    # Schéma visuel
    st.markdown("""
    ```
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                        PIPELINE DE TRAITEMENT                             ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║                                                                           ║
    ║   ENTRAÎNEMENT                           PRODUCTION (nouvelles images)    ║
    ║   ─────────────                          ─────────────────────────────    ║
    ║                                                                           ║
    ║   Image ───┬─── Pré-traitement ──────►   Image ─── Pré-traitement         ║
    ║            │    (CLAHE, Masque)                    (IDENTIQUE !)          ║
    ║            │          │                                  │                ║
    ║            │          ▼                                  │                ║
    ║            └─── Augmentation                             │                ║
    ║                 (Rotation, Zoom)                         │                ║
    ║                 [ALÉATOIRE]                              │                ║
    ║                      │                                   │                ║
    ║                      ▼                                   ▼                ║
    ║                  MODÈLE ◄──────────────────────────► MODÈLE               ║
    ║                      │                                   │                ║
    ║                      ▼                                   ▼                ║
    ║                Apprentissage                        Prédiction            ║
    ║                                                                           ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    ```
    """)
    
    # Tableau comparatif
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔄 Augmentation
        
        | Aspect | Détail |
        |--------|--------|
        | **Quand ?** | Entraînement uniquement |
        | **Comment ?** | Transformations aléatoires |
        | **En production ?** | ❌ NON |
        | **Exemples** | Rotation, Zoom, Translation |
        
        > Le modèle voit des variations → il apprend à généraliser
        """)
    
    with col2:
        st.markdown("""
        ### ⚙️ Pré-traitement
        
        | Aspect | Détail |
        |--------|--------|
        | **Quand ?** | Toujours (train + production) |
        | **Comment ?** | Transformation fixe, identique |
        | **En production ?** | ✅ OUI, obligatoire |
        | **Exemples** | CLAHE, Masquage, Normalisation |
        
        > Le modèle attend un format précis → on doit le respecter
        """)
    
    # Alerte conséquence
    st.error("""
    **⚠️ Conséquence pratique :**
    
    Si vous entraînez avec **CLAHE** mais oubliez de l'appliquer à une nouvelle radio...
    le modèle verra une image qu'il ne "comprend" pas → **prédiction incorrecte !**
    """)
    
    st.markdown("---")
    
    # =========================================================================
    # SECTION 3 : Résultats expérimentaux
    # =========================================================================
    st.header("3. 📊 Résultats expérimentaux")
    
    st.markdown("""
    Nous avons testé chaque augmentation **isolément** pour mesurer son impact réel.
    
    **Protocole :** 5 epochs, 2000 images, ResNet18 (tests rapides)
    """)
    
    # Données des expériences
    results_data = {
        'Augmentation': [
            'CLAHE (clip=3.0)', 
            'Zoom ±10%', 
            'Luminosité ±10%',
            'Translation ±5%', 
            'Rotation ±10°', 
            'Contraste ±20%',
            'CLAHE (clip=2.0)',
            'Baseline (sans)'
        ],
        'Accuracy Val (%)': [91.8, 91.4, 91.2, 91.0, 90.8, 90.8, 90.2, 89.2],
        'Δ vs Baseline': ['+2.6%', '+2.2%', '+2.0%', '+1.8%', '+1.6%', '+1.6%', '+1.0%', '—'],
        'Overfitting': ['Stable', '↓ Réduit', '↑ Augmenté', '↓ Réduit', 'Stable', '↓ Réduit', 'Stable', 'Référence'],
        'Type': ['Pré-trait.', 'Augment.', 'Augment.', 'Augment.', 'Augment.', 'Augment.', 'Pré-trait.', '—']
    }
    
    df_results = pd.DataFrame(results_data)
    
    # Affichage coloré
    def highlight_results(row):
        if row['Augmentation'] == 'Baseline (sans)':
            return ['background-color: #f0f0f0'] * len(row)
        elif 'CLAHE' in row['Augmentation']:
            return ['background-color: #fff3cd'] * len(row)  # Jaune = pré-traitement
        elif '↓' in row['Overfitting']:
            return ['background-color: #d4edda'] * len(row)  # Vert = bon
        elif '↑' in row['Overfitting']:
            return ['background-color: #f8d7da'] * len(row)  # Rouge = attention
        return [''] * len(row)
    
    st.dataframe(
        df_results.style.apply(highlight_results, axis=1),
        use_container_width=True,
        hide_index=True
    )
    
    # Légende
    st.markdown("""
    **Légende :**
    - 🟨 Jaune = Pré-traitement (à appliquer aussi en production)
    - 🟩 Vert = Réduit l'overfitting
    - 🟥 Rouge = Attention, peut augmenter l'overfitting
    """)
    
    # Graphique
    fig = go.Figure()
    
    colors = ['#ffc107' if 'CLAHE' in x else '#28a745' if x != 'Baseline (sans)' else '#6c757d' 
              for x in results_data['Augmentation']]
    
    fig.add_trace(go.Bar(
        x=results_data['Accuracy Val (%)'],
        y=results_data['Augmentation'],
        orientation='h',
        marker_color=colors,
        text=[f"{x}%" for x in results_data['Accuracy Val (%)']],
        textposition='outside'
    ))
    
    fig.add_vline(x=89.2, line_dash="dash", line_color="gray", 
                  annotation_text="Baseline", annotation_position="top")
    
    fig.update_layout(
        title="Impact des augmentations sur l'accuracy",
        xaxis_title="Accuracy Validation (%)",
        yaxis_title="",
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # =========================================================================
    # SECTION 4 : Augmentation du masque
    # =========================================================================
    st.header("4. 🎭 Cas particulier : Augmentation du masque")
    
    st.markdown("""
    Pour les modèles entraînés sur images **masquées**, un risque supplémentaire existe :
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### ⚠️ Le risque
        
        Si le masque a **toujours les mêmes contours**, le modèle peut apprendre :
        
        > "Contour net à cet endroit précis = COVID"
        
        Au lieu de :
        
        > "Opacités dans les poumons = COVID"
        
        C'est un **biais d'apprentissage** !
        """)
    
    with col2:
        st.markdown("""
        ### ✅ La solution
        
        Varier légèrement les contours du masque :
        
        | Technique | Effet |
        |-----------|-------|
        | Zoom ±2% | Masque légèrement plus grand/petit |
        | Érosion/Dilatation | Bords plus ou moins larges |
        | Flou des bords | Transition douce |
        
        → Le modèle ne peut plus "tricher" avec les contours
        """)
    
    # Schéma visuel
    st.markdown("""
    ```
    SANS variation du masque          AVEC variation du masque
    ┌────────────────────────┐        ┌────────────────────────┐
    │                        │        │                        │
    │     ┌──────────┐       │        │     ┌~~~~~~~~~~┐       │
    │     │▓▓▓▓▓▓▓▓▓▓│       │        │    /▓▓▓▓▓▓▓▓▓▓\\      │
    │     │▓ POUMONS ▓│       │        │   │▓▓ POUMONS ▓│      │
    │     │▓▓▓▓▓▓▓▓▓▓│       │        │    \\▓▓▓▓▓▓▓▓▓▓/       │
    │     └──────────┘       │        │     └~~~~~~~~~~┘       │
    │                        │        │                        │
    │  Contours IDENTIQUES   │        │  Contours VARIABLES    │
    │  → Risque de biais     │        │  → Anti-biais ✓        │
    └────────────────────────┘        └────────────────────────┘
    ```
    """)
    
    st.markdown("---")
    
    # =========================================================================
    # SECTION 5 : Choix retenus
    # =========================================================================
    st.header("5. ✅ Paramètres retenus pour le projet")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Augmentations (entraînement uniquement)
        
        ```python
        AUGMENTATION_PARAMS = {
            'rotation_range': 10,     # ±10°
            'zoom_range': (0.9, 1.1), # ±10%
            'shift_range': 0.05,      # ±5%
            'contrast_range': 0.20,   # ±20%
        }
        ```
        
        **Gain estimé :** +2-3% accuracy
        """)
    
    with col2:
        st.markdown("""
        ### Pré-traitements (toujours appliqués)
        
        ```python
        PREPROCESSING = {
            'resize': (224, 224),
            'normalize': True,
            # CLAHE optionnel (voir impact)
        }
        ```
        
        **⚠️ À appliquer aussi en production !**
        """)
    
    # Note importante
    st.info("""
    **💡 Note importante pour le déploiement**
    
    Nous avons choisi de **ne pas utiliser CLAHE** par défaut pour simplifier le déploiement.
    
    Cela permet d'envoyer directement une radio au modèle sans pré-traitement complexe,
    au prix d'un léger sacrifice d'accuracy (~2.6%).
    
    Cette décision est un **compromis pragmatique** entre performance et facilité d'utilisation.
    """)
    
    # =========================================================================
    # SECTION 6 : Résumé visuel
    # =========================================================================
    st.header("6. 📋 Résumé")
    
    st.markdown("""
    | Question | Réponse |
    |----------|---------|
    | **L'augmentation améliore-t-elle les résultats ?** | ✅ Oui, +2-3% accuracy |
    | **Quelles augmentations utiliser ?** | Zoom, Translation, Contraste, Rotation |
    | **Faut-il quelque chose en production ?** | Non (si pas de CLAHE) |
    | **Et pour le modèle masqué ?** | Ajouter variation des contours du masque |
    | **Flip horizontal ?** | ❌ Non ! Anatomie non symétrique |
    """)


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Point d'entree principal"""
    
    st.set_page_config(
        page_title="TFE - Pathologies Pulmonaires",
        page_icon="🫁",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Sidebar navigation
    st.sidebar.title("TFE Dashboard")
    st.sidebar.markdown("**Pathologies Pulmonaires**")
    st.sidebar.markdown("---")
    
    pages = [
        "Accueil",
        "Methodologie",
        "Resultats",
        "Augmentation",
        "Validation Biais",
        "Grad-CAM",
        "Analyse Erreurs",
        "Doc Academique",
        "Doc Auto-Generee",
        "A Propos"
    ]
    
    page = st.sidebar.radio(
        "Navigation",
        pages,
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.caption("Master AI & Data Science")
    st.sidebar.caption("DataScientest 2024-25")
    
    # Routing
    if page == "Accueil":
        render_home_page()
    elif page == "Methodologie":
        render_methodology_page()
    elif page == "Resultats":
        render_results_page()
    elif page == "Augmentation":
        render_augmentation_page()
    elif page == "Validation Biais":
        render_bias_validation_page()
    elif page == "Grad-CAM":
        render_gradcam_page()
    elif page == "Analyse Erreurs":
        render_error_analysis_page()
    elif page == "Doc Academique":
        render_documentation_page("academic")
    elif page == "Doc Auto-Generee":
        render_documentation_page("auto")
    elif page == "A Propos":
        render_about_page()


if __name__ == '__main__':
    main()
