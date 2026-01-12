"""
================================================================================
TFE V5 - Package Modules
================================================================================
Modules partages pour tous les notebooks du projet.

Modules disponibles:
    - config: Gestion des chemins et environnement
    - export_helper: Export de documentation vers dashboard
    - cache_helper: Cache des calculs longs
    - auto_analysis: Analyse automatique et alertes
    - model_helper: Sauvegarde/chargement des modeles

Usage standard dans un notebook:
    
    from modules.config import setup_notebook_environment, Paths
    from modules.export_helper import init_incremental_export
    from modules.cache_helper import NotebookCache, save_checkpoint, load_checkpoint
    from modules.auto_analysis import AutoAnalyzer
    from modules.model_helper import save_model, load_model
    
    # Setup
    paths, config, data_available = setup_notebook_environment(notebook_name="01_EDA")
    exporter = init_incremental_export("01_EDA")
    cache = NotebookCache("01_EDA")
    analyzer = AutoAnalyzer(exporter)
================================================================================
"""

# =============================================================================
# CONFIG
# =============================================================================
from .config import (
    setup_notebook_environment,
    Paths,
    get_device,
    get_gpu_info,
    print_gpu_memory,
    get_class_distribution,
    print_class_distribution,
    CLASSES,
    CLASS_FOLDERS,
    NUM_CLASSES,
    IMAGE_SIZE,
    IMAGE_CHANNELS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_EPOCHS,
    # Noms standardises et valeurs attendues
    MetricNames,
    ExpectedResults,
)

# =============================================================================
# EXPORT HELPER
# =============================================================================
from .export_helper import (
    init_incremental_export,
    IncrementalExporter,
)

# =============================================================================
# CACHE HELPER
# =============================================================================
from .cache_helper import (
    NotebookCache,
    save_checkpoint,
    load_checkpoint,
    clean_all_caches,
)

# =============================================================================
# AUTO ANALYSIS
# =============================================================================
from .auto_analysis import (
    AutoAnalyzer,
    AlertLevel,
    Alert,
)

# =============================================================================
# MODEL HELPER
# =============================================================================
from .model_helper import (
    save_model,
    load_model,
    find_best_model,
    list_models,
    get_model_metrics,
)

# =============================================================================
# METADATA
# =============================================================================
__version__ = "5.0.0"
__author__ = "Benjamin, Payam, Dominique"
__project__ = "TFE - Detection Pathologies Pulmonaires"

__all__ = [
    # config
    'setup_notebook_environment',
    'Paths',
    'get_device',
    'get_gpu_info',
    'print_gpu_memory',
    'get_class_distribution',
    'print_class_distribution',
    'CLASSES',
    'CLASS_FOLDERS',
    'NUM_CLASSES',
    'IMAGE_SIZE',
    'IMAGE_CHANNELS',
    'DEFAULT_BATCH_SIZE',
    'DEFAULT_LEARNING_RATE',
    'DEFAULT_EPOCHS',
    'MetricNames',
    'ExpectedResults',
    # export_helper
    'init_incremental_export',
    'IncrementalExporter',
    # cache_helper
    'NotebookCache',
    'save_checkpoint',
    'load_checkpoint',
    'clean_all_caches',
    # auto_analysis
    'AutoAnalyzer',
    'AlertLevel',
    'Alert',
    # model_helper
    'save_model',
    'load_model',
    'find_best_model',
    'list_models',
    'get_model_metrics',
]
