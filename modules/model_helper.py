"""
================================================================================
Model Helper - Sauvegarde et chargement des modeles entraines
================================================================================
TFE V5 - Master AI & Data Science

Usage:
    from modules.model_helper import save_model, load_model
    
    # Sauvegarder
    save_model(
        model,
        filename="resnet50_best.pth",
        metrics={'accuracy': 0.947, 'f1_macro': 0.945},
        classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    )
    
    # Charger
    model, checkpoint = load_model(model_class, "resnet50_best.pth")
================================================================================
"""

import torch
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

# Import config pour les chemins (source unique de verite)
try:
    from modules.config import Paths
except ImportError:
    # Fallback si import depuis le meme dossier
    from config import Paths


def save_model(
    model: torch.nn.Module,
    filename: str = "model_best.pth",
    metrics: Optional[Dict[str, float]] = None,
    classes: Optional[List[str]] = None,
    model_dir: Optional[str] = None,
    history: Optional[Dict[str, list]] = None,
    extra_info: Optional[Dict[str, Any]] = None
) -> Path:
    """
    Sauvegarde un modele PyTorch avec ses metadonnees.
    
    Args:
        model: Modele PyTorch a sauvegarder
        filename: Nom du fichier (default: model_best.pth)
        metrics: Dictionnaire des metriques (accuracy, f1, etc.)
        classes: Liste des classes predites
        model_dir: Dossier de sauvegarde (default: Paths.MODELS)
        history: Historique d'entrainement (train_loss, val_loss, etc.)
        extra_info: Informations supplementaires
    
    Returns:
        Path du fichier sauvegarde
    
    Example:
        save_model(
            model,
            filename="resnet50_brut_best.pth",
            metrics={'accuracy': 0.947, 'f1_macro': 0.945},
            classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
        )
    """
    # Utiliser Paths.MODELS comme source de verite
    if model_dir is None:
        save_dir = Paths.MODELS
    else:
        save_dir = Path(model_dir)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Preparer le checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'saved_at': datetime.now().isoformat(),
    }
    
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    if classes is not None:
        checkpoint['classes'] = classes
    
    if history is not None:
        checkpoint['history'] = history
    
    if extra_info is not None:
        checkpoint['extra_info'] = extra_info
    
    # Sauvegarder
    save_path = save_dir / filename
    torch.save(checkpoint, save_path)
    
    size_mb = save_path.stat().st_size / 1024 / 1024
    
    print(f"[OK] Modele sauvegarde: {save_path}")
    print(f"     Taille: {size_mb:.1f} MB")
    
    if metrics:
        print("     Metriques:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"       - {key}: {value:.4f}")
            else:
                print(f"       - {key}: {value}")
    
    return save_path


def load_model(
    model_class: torch.nn.Module,
    filename: str = "model_best.pth",
    model_dir: Optional[str] = None,
    device: str = 'cpu',
    strict: bool = True
) -> tuple:
    """
    Charge un modele PyTorch sauvegarde.
    
    Args:
        model_class: Instance du modele (architecture deja definie)
        filename: Nom du fichier
        model_dir: Dossier des modeles
        device: 'cpu', 'cuda' ou 'mps'
        strict: Verification stricte des poids
    
    Returns:
        tuple: (model, checkpoint_dict)
    
    Example:
        model = ResNet50Classifier(num_classes=4)
        model, checkpoint = load_model(model, "resnet50_best.pth")
        print(checkpoint['metrics'])
    """
    # Determiner le chemin (utilise Paths.MODELS)
    if model_dir is None:
        model_path = Paths.MODELS / filename
    else:
        model_path = Path(model_dir) / filename
    
    if not model_path.exists():
        raise FileNotFoundError(f"Modele introuvable: {model_path}")
    
    # Charger le checkpoint
    # checkpoint = torch.load(model_path, map_location=torch.device(device))
    # Après  
    checkpoint = torch.load(model_path, map_location=torch.device(device), weights_only=False)
    
    # Charger les poids
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model_class.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    else:
        # Format ancien (juste les poids)
        model_class.load_state_dict(checkpoint, strict=strict)
        checkpoint = {'model_state_dict': checkpoint}
    
    model_class.eval()
    
    print(f"[OK] Modele charge: {model_path}")
    
    if 'metrics' in checkpoint:
        print("     Metriques:")
        for key, value in checkpoint['metrics'].items():
            if isinstance(value, float):
                print(f"       - {key}: {value:.4f}")
            else:
                print(f"       - {key}: {value}")
    
    return model_class, checkpoint


def find_best_model(pattern: str = "*best*.pth", 
                    model_dir: Optional[str] = None) -> Optional[Path]:
    """
    Trouve le meilleur modele selon un pattern.
    
    Args:
        pattern: Pattern glob (default: *best*.pth)
        model_dir: Dossier des modeles
    
    Returns:
        Path du modele trouve ou None
    """
    if model_dir is None:
        models_dir = Paths.MODELS
    else:
        models_dir = Path(model_dir)
    
    if not models_dir.exists():
        return None
    
    models = list(models_dir.glob(pattern))
    
    if not models:
        return None
    
    # Retourner le plus recent
    return max(models, key=lambda p: p.stat().st_mtime)


def list_models(model_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Liste tous les modeles disponibles.
    
    Args:
        model_dir: Dossier des modeles
    
    Returns:
        Liste de dicts avec infos des modeles
    """
    if model_dir is None:
        models_dir = Paths.MODELS
    else:
        models_dir = Path(model_dir)
    
    if not models_dir.exists():
        print("[INFO] Aucun dossier models/")
        return []
    
    models = []
    
    for model_path in sorted(models_dir.glob("*.pth")):
        size_mb = model_path.stat().st_size / 1024 / 1024
        
        info = {
            'filename': model_path.name,
            'path': str(model_path),
            'size_mb': round(size_mb, 1),
            'modified': datetime.fromtimestamp(model_path.stat().st_mtime).isoformat()
        }
        
        # Essayer de charger les metadonnees
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            if isinstance(checkpoint, dict):
                if 'metrics' in checkpoint:
                    info['metrics'] = checkpoint['metrics']
                if 'classes' in checkpoint:
                    info['classes'] = checkpoint['classes']
                if 'saved_at' in checkpoint:
                    info['saved_at'] = checkpoint['saved_at']
        except:
            pass
        
        models.append(info)
    
    # Afficher
    print(f"\n[MODELS] {len(models)} modele(s) trouve(s):")
    for m in models:
        print(f"  - {m['filename']} ({m['size_mb']} MB)")
        if 'metrics' in m:
            acc = m['metrics'].get('accuracy', 'N/A')
            if isinstance(acc, float):
                print(f"      Accuracy: {acc:.2%}")
    
    return models


def get_model_metrics(filename: str, model_dir: Optional[str] = None) -> Optional[Dict]:
    """
    Recupere les metriques d'un modele sans le charger completement.
    
    Args:
        filename: Nom du fichier
        model_dir: Dossier des modeles
    
    Returns:
        Dict des metriques ou None
    """
    if model_dir is None:
        model_path = Paths.MODELS / filename
    else:
        model_path = Path(model_dir) / filename
    
    if not model_path.exists():
        return None
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'metrics' in checkpoint:
            return checkpoint['metrics']
    except:
        pass
    
    return None


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    print("\n=== TEST MODEL HELPER ===\n")
    
    # Creer un modele simple pour test
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 5),
        torch.nn.ReLU(),
        torch.nn.Linear(5, 4)
    )
    
    # Sauvegarder
    save_model(
        model,
        filename="test_model.pth",
        metrics={'accuracy': 0.95, 'f1_macro': 0.94},
        classes=['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    )
    
    # Lister
    list_models()
    
    # Charger
    model2 = torch.nn.Sequential(
        torch.nn.Linear(10, 5),
        torch.nn.ReLU(),
        torch.nn.Linear(5, 4)
    )
    
    model2, checkpoint = load_model(model2, "test_model.pth")
    
    print("\n[OK] Test model_helper reussi")
