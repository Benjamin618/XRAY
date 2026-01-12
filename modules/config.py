"""
================================================================================
TFE V5 - Module de Configuration
================================================================================
Gestion centralisee des chemins, environnement et parametres du projet.

Usage:
    from config import setup_notebook_environment, Paths
    
    paths, config, data_available = setup_notebook_environment(
        notebook_name="01 - EDA"
    )
================================================================================
"""

import os
import sys
from pathlib import Path
from typing import Tuple, Dict, Optional
import warnings

# Supprimer warnings inutiles
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


# ============================================================================
# DETECTION AUTOMATIQUE DES CHEMINS
# ============================================================================

def find_project_root() -> Path:
    """
    Trouve la racine du projet en cherchant des marqueurs.
    Cherche : requirements.txt, app_dashboard.py, notebooks/, modules/
    """
    current = Path.cwd()
    
    # Marqueurs de racine projet
    markers = ['requirements.txt', 'app_dashboard.py', 'README.md']
    dirs_markers = ['notebooks', 'modules', 'models']
    
    # Remonter jusqu'a 5 niveaux
    for _ in range(5):
        # Verifier marqueurs fichiers
        for marker in markers:
            if (current / marker).exists():
                return current
        
        # Verifier marqueurs dossiers
        for dir_marker in dirs_markers:
            if (current / dir_marker).is_dir():
                return current
        
        # Remonter d'un niveau
        parent = current.parent
        if parent == current:
            break
        current = parent
    
    # Fallback : repertoire courant
    return Path.cwd()


def find_data_root() -> Path:
    """
    Trouve le repertoire des donnees.
    Cherche dans l'ordre :
    1. Variable d'environnement TFE_DATA_PATH
    2. ../data (relatif au projet)
    3. Chemin absolu Windows par defaut
    """
    # 1. Variable d'environnement
    env_path = os.environ.get('TFE_DATA_PATH')
    if env_path and Path(env_path).exists():
        return Path(env_path)
    
    # 2. Relatif au projet
    project_root = find_project_root()
    relative_paths = [
        project_root / 'data',
        project_root.parent / 'data',
        project_root / '..' / 'data',
    ]
    
    for path in relative_paths:
        if path.exists() and (path / 'COVID').exists():
            return path.resolve()
    
    # 3. Chemin absolu par defaut (Windows)
    default_paths = [
        Path(r"D:\DataScientest\X-Ray\TFE - xRay\mar25cds_x_ray\data"),
        Path(r"C:\Users\benja\DS_projects\XRAY\data\COVID-19_Radiography_Dataset"),
        Path.home() / "Data" / "COVID-19-Radiography",
    ]
    
    for path in default_paths:
        if path.exists():
            return path
    
    # Fallback
    return project_root / 'data'


# ============================================================================
# CLASSE PATHS - GESTION DES CHEMINS
# ============================================================================

class Paths:
    """
    Classe centralisee pour tous les chemins du projet.
    
    Attributs:
        ROOT: Racine du projet
        DATA_ROOT: Racine des donnees
        MODELS: Dossier des modeles
        OUTPUTS: Dossier des sorties
        DOCS: Documentation academique
        DOCS_AUTO: Documentation auto-generee
    """
    
    # Chemins de base (initialises au chargement du module)
    ROOT = find_project_root()
    DATA_ROOT = find_data_root()    
    # Sous-repertoires projet
    MODULES = ROOT / "modules"
    NOTEBOOKS = ROOT / "notebooks"
    MODELS = ROOT / "models"
    OUTPUTS = ROOT / "outputs"
    DOCS = ROOT / "docs"
    DOCS_AUTO = ROOT / "docs_auto"
    
    # Sous-repertoires outputs
    FIGURES = OUTPUTS / "figures"
    RESULTS = OUTPUTS / "results"
    LOGS = OUTPUTS / "logs"
    CACHE = OUTPUTS / "cache"
    
    # Donnees traitees (dans le projet, pas dans DATA_ROOT)
    PROCESSED = ROOT / "data" / "processed"
    DATASET_FILE = PROCESSED / "dataset_preprocessed.npz"
    AUGMENTED_DATASET_FILE = PROCESSED / "dataset_augmented.npz"
    
    # Classes du dataset
    CLASSES = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    CLASS_FOLDERS = {
        'COVID': 'COVID',
        'Lung_Opacity': 'Lung_Opacity',
        'Normal': 'Normal',
        'Viral_Pneumonia': 'Viral Pneumonia'
    }
    
    @classmethod
    def create_all(cls) -> None:
        """Cree tous les repertoires necessaires."""
        dirs_to_create = [
            cls.MODELS,
            cls.OUTPUTS,
            cls.FIGURES,
            cls.RESULTS,
            cls.LOGS,
            cls.CACHE,
            cls.DOCS,
            cls.DOCS_AUTO,
        ]
        
        for dir_path in dirs_to_create:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_notebook_output_dir(cls, notebook_name: str) -> Path:
        """
        Retourne le repertoire de sortie pour un notebook specifique.
        
        Args:
            notebook_name: Nom du notebook (ex: "01 - EDA")
        
        Returns:
            Path vers outputs/results/nom_normalise/
        """
        # Normaliser le nom
        normalized = notebook_name.lower()
        normalized = normalized.replace(' - ', '_')
        normalized = normalized.replace(' ', '_')
        normalized = normalized.replace('é', 'e').replace('è', 'e')
        normalized = normalized.replace('à', 'a').replace('ù', 'u')
        
        output_dir = cls.RESULTS / normalized
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    
    @classmethod
    def get_notebook_figures_dir(cls, notebook_name: str) -> Path:
        """
        Retourne le repertoire des figures pour un notebook specifique.
        
        Args:
            notebook_name: Nom du notebook
        
        Returns:
            Path vers outputs/figures/nom_normalise/
        """
        normalized = notebook_name.lower().replace(' - ', '_').replace(' ', '_')
        figures_dir = cls.FIGURES / normalized
        figures_dir.mkdir(parents=True, exist_ok=True)
        return figures_dir
    
    @classmethod
    def get_class_dir(cls, class_name: str) -> Path:
        """
        Retourne le repertoire d'une classe.
        
        Args:
            class_name: Nom de la classe (ex: 'COVID', 'Normal')
        
        Returns:
            Path vers data/NomClasse/
        """
        folder = cls.CLASS_FOLDERS.get(class_name, class_name)
        return cls.DATA_ROOT / folder
    
    @classmethod
    def get_all_images(cls, class_name: str) -> list:
        """
        Retourne toutes les images d'une classe.
        
        Args:
            class_name: Nom de la classe
        
        Returns:
            Liste des chemins vers les images
        """
        class_dir = cls.get_class_dir(class_name)
        images_dir = class_dir / "images"
        
        if not images_dir.exists():
            return []
        
        return sorted(images_dir.glob("*.png"))
    
    @classmethod
    def get_all_masks(cls, class_name: str) -> list:
        """
        Retourne tous les masques d'une classe.
        
        Args:
            class_name: Nom de la classe
        
        Returns:
            Liste des chemins vers les masques
        """
        class_dir = cls.get_class_dir(class_name)
        masks_dir = class_dir / "masks"
        
        if not masks_dir.exists():
            return []
        
        return sorted(masks_dir.glob("*.png"))
    
    @classmethod
    def check_data_available(cls) -> bool:
        """Verifie si les donnees sont disponibles."""
        if not cls.DATA_ROOT.exists():
            return False
        
        # Verifier au moins une classe
        for class_name in cls.CLASSES:
            images = cls.get_all_images(class_name)
            if len(images) > 0:
                return True
        
        return False
    
    @classmethod
    def get_summary(cls) -> Dict:
        """Retourne un resume des chemins et disponibilite."""
        return {
            'root': str(cls.ROOT),
            'data_root': str(cls.DATA_ROOT),
            'data_available': cls.check_data_available(),
            'models_dir': str(cls.MODELS),
            'outputs_dir': str(cls.OUTPUTS),
        }


# ============================================================================
# DETECTION GPU
# ============================================================================

def get_device() -> str:
    """
    Detecte le meilleur device disponible.
    
    Returns:
        'cuda' si GPU NVIDIA disponible
        'mps' si Apple Silicon
        'cpu' sinon
    """
    try:
        import torch
        
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    except ImportError:
        return 'cpu'


def get_gpu_info() -> Dict:
    """
    Retourne les informations sur le GPU.
    
    Returns:
        Dict avec name, memory_total, memory_free
    """
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            memory_free = (torch.cuda.get_device_properties(0).total_memory - 
                          torch.cuda.memory_allocated(0)) / 1e9
            
            return {
                'name': gpu_name,
                'memory_total': f"{memory_total:.1f} GB",
                'memory_free': f"{memory_free:.1f} GB",
                'available': True
            }
        else:
            return {'name': 'CPU', 'available': False}
    
    except ImportError:
        return {'name': 'CPU (PyTorch non installe)', 'available': False}


def print_gpu_memory():
    """Affiche l'utilisation memoire GPU."""
    try:
        import torch
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1e9
            cached = torch.cuda.memory_reserved(0) / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            print(f"GPU Memory: {allocated:.2f}GB allocated, {cached:.2f}GB cached, {total:.2f}GB total")
        else:
            print("GPU non disponible")
    
    except ImportError:
        print("PyTorch non installe")


# ============================================================================
# SETUP ENVIRONNEMENT NOTEBOOK
# ============================================================================

def setup_notebook_environment(
    seed: int = 42,
    notebook_name: Optional[str] = None
) -> Tuple[Paths, Dict, bool]:
    """
    Configure l'environnement pour un notebook.
    
    Args:
        seed: Graine aleatoire pour reproductibilite
        notebook_name: Nom du notebook (optionnel)
    
    Returns:
        Tuple (Paths, config_dict, data_available)
    
    Usage:
        paths, config, data_available = setup_notebook_environment(
            notebook_name="01 - EDA"
        )
    """
    import numpy as np
    
    # Fixer seed
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    # Creer repertoires
    Paths.create_all()
    
    # Config
    device = get_device()
    gpu_info = get_gpu_info()
    
    config = {
        'seed': seed,
        'device': device,
        'gpu_name': gpu_info.get('name', 'N/A'),
        'gpu_memory': gpu_info.get('memory_total', 'N/A'),
    }
    
    # Ajouter output_dir si notebook_name fourni
    if notebook_name:
        config['output_dir'] = Paths.get_notebook_output_dir(notebook_name)
        config['figures_dir'] = Paths.get_notebook_figures_dir(notebook_name)
    
    # Verifier donnees
    data_available = Paths.check_data_available()
    
    # Afficher resume
    print("=" * 60)
    if notebook_name:
        print(f"Configuration Notebook: {notebook_name}")
    else:
        print("Configuration Environnement TFE")
    print("=" * 60)
    print(f"ROOT: {Paths.ROOT}")
    print(f"DATA: {Paths.DATA_ROOT}")
    print(f"OUTPUTS: {Paths.OUTPUTS}")
    print(f"Device: {device}")
    if gpu_info.get('available'):
        print(f"GPU: {gpu_info['name']} ({gpu_info['memory_total']})")
    print(f"Data disponible: {'Oui' if data_available else 'Non'}")
    if notebook_name:
        print(f"Output dir: {config['output_dir']}")
    print("=" * 60)
    
    if not data_available:
        print("\nATTENTION: Donnees non trouvees!")
        print(f"Chemin attendu: {Paths.DATA_ROOT}")
        print("Options:")
        print("  1. Definir TFE_DATA_PATH dans les variables d'environnement")
        print("  2. Placer les donnees dans le dossier 'data/' du projet")
    
    return Paths, config, data_available


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def get_class_distribution() -> Dict[str, int]:
    """
    Retourne la distribution des classes.
    
    Returns:
        Dict {classe: nombre_images}
    """
    distribution = {}
    
    for class_name in Paths.CLASSES:
        images = Paths.get_all_images(class_name)
        distribution[class_name] = len(images)
    
    return distribution


def print_class_distribution():
    """Affiche la distribution des classes."""
    distribution = get_class_distribution()
    total = sum(distribution.values())
    
    print("\nDistribution des classes:")
    print("-" * 40)
    for class_name, count in distribution.items():
        pct = (count / total * 100) if total > 0 else 0
        bar = "█" * int(pct / 5)
        print(f"{class_name:20s}: {count:5d} ({pct:5.1f}%) {bar}")
    print("-" * 40)
    print(f"{'Total':20s}: {total:5d}")


# ============================================================================
# CONSTANTES GLOBALES
# ============================================================================

# Classes disponibles
CLASSES = Paths.CLASSES
CLASS_FOLDERS = Paths.CLASS_FOLDERS

# Nombre de classes
NUM_CLASSES = len(CLASSES)

# Parametres d'images
IMAGE_SIZE = 299
IMAGE_CHANNELS = 3

# Parametres d'entrainement par defaut
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_EPOCHS = 20


# ============================================================================
# NOMS STANDARDISES DES METRIQUES (SOURCE UNIQUE DE VERITE)
# ============================================================================

class MetricNames:
    """
    Noms standardises pour toutes les metriques du projet.
    
    IMPORTANT: Utiliser ces constantes dans tous les notebooks pour garantir
    la coherence entre l'export et l'affichage dashboard.
    
    Usage:
        from modules.config import MetricNames
        exporter.add_metric(MetricNames.ACCURACY_TEST, 0.9479)
    """
    # Metriques generales
    TOTAL_IMAGES = "total_images"
    TRAIN_IMAGES = "train_images"
    VAL_IMAGES = "val_images"
    TEST_IMAGES = "test_images"
    
    # Metriques de performance
    ACCURACY_TRAIN = "accuracy_train"
    ACCURACY_VAL = "accuracy_val"
    ACCURACY_TEST = "accuracy_test"
    
    F1_MACRO = "f1_macro"
    F1_WEIGHTED = "f1_weighted"
    PRECISION_MACRO = "precision_macro"
    RECALL_MACRO = "recall_macro"
    
    # Metriques de validation biais
    ACCURACY_TEST_MASKED = "accuracy_test_masked"
    DELTA_MASK = "delta_mask"  # Difference brut - masque
    
    # Metriques d'entrainement
    TRAIN_TIME = "train_time_seconds"
    EPOCHS = "epochs"
    BEST_EPOCH = "best_epoch"


# ============================================================================
# RESULTATS ATTENDUS (BASÉS SUR LITTERATURE ET HYPOTHESES)
# ============================================================================

class ExpectedResults:
    """
    Valeurs ATTENDUES basees sur la litterature scientifique et nos hypotheses.
    
    Ces valeurs sont des OBJECTIFS THEORIQUES, pas des garanties.
    Elles permettent de comparer les resultats reels aux attentes.
    
    Structure:
        MODEL_NAME = {
            MetricNames.XXX: {
                "expected": valeur_attendue,
                "tolerance": marge_acceptable,
                "source": "Reference ou justification"
            }
        }
    """
    
    # -------------------------------------------------------------------------
    # ML CLASSIQUE - Random Forest
    # -------------------------------------------------------------------------
    RANDOM_FOREST = {
        MetricNames.ACCURACY_TEST: {
            "expected": 65.0,
            "tolerance": 8.0,
            "source": "Baseline ML sur features HOG/LBP - performances limitees attendues"
        },
        MetricNames.F1_WEIGHTED: {
            "expected": 63.0,
            "tolerance": 8.0,
            "source": "F1 generalement proche de l'accuracy pour donnees equilibrees"
        },
    }
    
    RANDOM_FOREST_MASKED = {
        MetricNames.ACCURACY_TEST: {
            "expected": 60.0,
            "tolerance": 10.0,
            "source": "Degradation attendue car features extraites sur zone reduite"
        },
        MetricNames.DELTA_MASK: {
            "expected": -5.0,
            "tolerance": 5.0,
            "source": "Delta negatif si modele utilisait artefacts equipement"
        },
    }
    
    # -------------------------------------------------------------------------
    # ML CLASSIQUE - SVM
    # -------------------------------------------------------------------------
    SVM = {
        MetricNames.ACCURACY_TEST: {
            "expected": 68.0,
            "tolerance": 8.0,
            "source": "SVM lineaire souvent legerement meilleur que RF sur HOG"
        },
        MetricNames.F1_WEIGHTED: {
            "expected": 66.0,
            "tolerance": 8.0,
            "source": "Performances comparables a l'accuracy"
        },
    }
    
    SVM_MASKED = {
        MetricNames.ACCURACY_TEST: {
            "expected": 63.0,
            "tolerance": 10.0,
            "source": "Degradation attendue similaire a RF"
        },
        MetricNames.DELTA_MASK: {
            "expected": -5.0,
            "tolerance": 5.0,
            "source": "Delta comparable a RF"
        },
    }
    
    # -------------------------------------------------------------------------
    # CNN CUSTOM (from scratch)
    # -------------------------------------------------------------------------
    CNN_CUSTOM = {
        MetricNames.ACCURACY_TEST: {
            "expected": 82.0,
            "tolerance": 5.0,
            "source": "CNN simple sans pre-entrainement - amelioration vs ML classique"
        },
        MetricNames.F1_MACRO: {
            "expected": 80.0,
            "tolerance": 5.0,
            "source": "Performances moderees attendues sans transfer learning"
        },
    }
    
    CNN_CUSTOM_MASKED = {
        MetricNames.ACCURACY_TEST: {
            "expected": 80.0,
            "tolerance": 5.0,
            "source": "Faible degradation si CNN apprend features pathologiques"
        },
        MetricNames.DELTA_MASK: {
            "expected": -2.0,
            "tolerance": 3.0,
            "source": "CNN devrait etre plus robuste que ML classique"
        },
    }
    
    # -------------------------------------------------------------------------
    # RESNET50 (Transfer Learning)
    # -------------------------------------------------------------------------
    RESNET50 = {
        MetricNames.ACCURACY_TEST: {
            "expected": 94.0,
            "tolerance": 3.0,
            "source": "Litterature COVID-19 X-Ray: ResNet50 atteint 93-96% (Wang et al., 2020)"
        },
        MetricNames.F1_MACRO: {
            "expected": 93.0,
            "tolerance": 3.0,
            "source": "F1 macro proche de l'accuracy pour modeles performants"
        },
    }
    
    RESNET50_MASKED = {
        MetricNames.ACCURACY_TEST: {
            "expected": 92.0,
            "tolerance": 3.0,
            "source": "Faible degradation attendue si modele robuste"
        },
        MetricNames.DELTA_MASK: {
            "expected": -2.0,
            "tolerance": 2.0,
            "source": "Delta < 3% = modele detecte vraies pathologies (hypothese cle)"
        },
    }
    
    # -------------------------------------------------------------------------
    # METHODES UTILITAIRES
    # -------------------------------------------------------------------------
    
    @classmethod
    def get_expected(cls, model_name: str, metric_name: str) -> dict:
        """
        Recupere les valeurs attendues pour un modele et une metrique.
        
        Args:
            model_name: Nom du modele (ex: "RESNET50", "RANDOM_FOREST_MASKED")
            metric_name: Nom de la metrique (utiliser MetricNames.XXX)
        
        Returns:
            Dict avec 'expected', 'tolerance', 'source' ou None si non defini
        """
        model_data = getattr(cls, model_name.upper(), None)
        if model_data is None:
            return None
        return model_data.get(metric_name)
    
    @classmethod
    def compare(cls, model_name: str, metric_name: str, actual_value: float) -> dict:
        """
        Compare une valeur reelle avec la valeur attendue.
        
        Args:
            model_name: Nom du modele
            metric_name: Nom de la metrique
            actual_value: Valeur reelle obtenue
        
        Returns:
            Dict avec 'expected', 'actual', 'delta', 'status', 'within_tolerance'
        """
        expected_data = cls.get_expected(model_name, metric_name)
        
        if expected_data is None:
            return {
                "expected": None,
                "actual": actual_value,
                "delta": None,
                "status": "no_reference",
                "within_tolerance": None,
                "comment": "Pas de valeur de reference definie"
            }
        
        expected = expected_data["expected"]
        tolerance = expected_data["tolerance"]
        delta = actual_value - expected
        within_tolerance = abs(delta) <= tolerance
        
        if within_tolerance:
            if delta >= 0:
                status = "success"  # Dans tolerance, au-dessus
            else:
                status = "ok"  # Dans tolerance, en-dessous
        else:
            if delta > 0:
                status = "above"  # Hors tolerance, meilleur qu'attendu
            else:
                status = "below"  # Hors tolerance, moins bon qu'attendu
        
        return {
            "expected": expected,
            "tolerance": tolerance,
            "actual": actual_value,
            "delta": delta,
            "status": status,
            "within_tolerance": within_tolerance,
            "source": expected_data.get("source", "")
        }
    
    @classmethod
    def generate_comment(cls, model_name: str, metric_name: str, actual_value: float) -> str:
        """
        Genere un commentaire automatique basé sur la comparaison.
        
        Returns:
            Commentaire textuel pour la documentation
        """
        comparison = cls.compare(model_name, metric_name, actual_value)
        
        if comparison["expected"] is None:
            return ""
        
        expected = comparison["expected"]
        delta = comparison["delta"]
        status = comparison["status"]
        
        if status == "success":
            return f"Resultat conforme aux attentes (+{delta:.1f}% vs {expected:.1f}% attendu)"
        elif status == "ok":
            return f"Resultat conforme aux attentes ({delta:.1f}% vs {expected:.1f}% attendu)"
        elif status == "above":
            return f"Resultat superieur aux attentes (+{delta:.1f}% vs {expected:.1f}% attendu)"
        else:  # below
            return f"Resultat inferieur aux attentes ({delta:.1f}% vs {expected:.1f}% attendu)"


# ============================================================================
# TEST MODULE
# ============================================================================

if __name__ == "__main__":
    print("Test du module config.py")
    print("=" * 60)
    
    # Test setup
    paths, config, data_available = setup_notebook_environment(
        notebook_name="Test Config"
    )
    
    # Test distribution
    if data_available:
        print_class_distribution()
    
    print("\nTest termine avec succes!")
