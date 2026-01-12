#!/usr/bin/env python3
"""
================================================================================
TFE V5 - Verification de l'Installation
================================================================================
Script pour verifier que l'environnement est correctement configure.

Usage:
    python check_install.py
================================================================================
"""

import sys
from pathlib import Path


def print_header(title: str):
    """Affiche un header formate."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def print_result(name: str, success: bool, details: str = ""):
    """Affiche le resultat d'un test."""
    icon = "OK" if success else "ERREUR"
    status = f"[{icon}]"
    if details:
        print(f"  {status} {name}: {details}")
    else:
        print(f"  {status} {name}")


def check_python_version() -> bool:
    """Verifie la version de Python."""
    print_header("Version Python")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 10:
        print_result("Python", True, version_str)
        return True
    else:
        print_result("Python", False, f"{version_str} (3.10+ requis)")
        return False


def check_core_imports() -> bool:
    """Verifie les imports essentiels."""
    print_header("Imports Core")
    
    all_ok = True
    
    modules = [
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
        ("sklearn", "scikit-learn"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("tqdm", "tqdm"),
    ]
    
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            print_result(display_name, True)
        except ImportError as e:
            print_result(display_name, False, str(e))
            all_ok = False
    
    return all_ok


def check_deep_learning() -> bool:
    """Verifie PyTorch et dependances."""
    print_header("Deep Learning")
    
    all_ok = True
    
    # PyTorch
    try:
        import torch
        version = torch.__version__
        print_result("PyTorch", True, version)
    except ImportError:
        print_result("PyTorch", False, "Non installe")
        return False
    
    # TorchVision
    try:
        import torchvision
        version = torchvision.__version__
        print_result("TorchVision", True, version)
    except ImportError:
        print_result("TorchVision", False, "Non installe")
        all_ok = False
    
    # GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        print_result("GPU CUDA", True, f"{gpu_name} (CUDA {cuda_version})")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print_result("GPU MPS", True, "Apple Silicon")
    else:
        print_result("GPU", False, "Non disponible (mode CPU)")
    
    return all_ok


def check_dashboard() -> bool:
    """Verifie les dependances du dashboard."""
    print_header("Dashboard")
    
    all_ok = True
    
    modules = [
        ("streamlit", "Streamlit"),
        ("plotly", "Plotly"),
    ]
    
    for module_name, display_name in modules:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "?")
            print_result(display_name, True, version)
        except ImportError:
            print_result(display_name, False, "Non installe")
            all_ok = False
    
    return all_ok


def check_project_structure() -> bool:
    """Verifie la structure du projet."""
    print_header("Structure Projet")
    
    root = Path(__file__).parent
    all_ok = True
    
    # Dossiers requis
    required_dirs = [
        ("modules", "Modules Python"),
        ("notebooks", "Notebooks"),
        ("models", "Modeles"),
        ("outputs", "Sorties"),
    ]
    
    for dir_name, display_name in required_dirs:
        dir_path = root / dir_name
        if dir_path.exists():
            print_result(display_name, True, str(dir_path))
        else:
            print_result(display_name, False, f"{dir_path} non trouve")
            # Creer le dossier
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"      -> Cree automatiquement")
    
    # Fichiers requis
    required_files = [
        ("app_dashboard.py", "Dashboard"),
        ("requirements.txt", "Requirements"),
        ("README.md", "README"),
    ]
    
    for file_name, display_name in required_files:
        file_path = root / file_name
        if file_path.exists():
            print_result(display_name, True)
        else:
            print_result(display_name, False, "Non trouve")
            all_ok = False
    
    return all_ok


def check_data() -> bool:
    """Verifie la presence des donnees."""
    print_header("Donnees")
    
    # Chemins possibles
    root = Path(__file__).parent
    possible_paths = [
        root / "data",
        root.parent / "data",
        Path(r"C:\Users\benja\DS_projects\XRAY\data"),
    ]
    
    data_path = None
    for path in possible_paths:
        if path.exists() and (path / "COVID").exists():
            data_path = path
            break
    
    if data_path is None:
        print_result("Dataset", False, "Non trouve")
        print("\n  Chemins verifies:")
        for path in possible_paths:
            print(f"    - {path}")
        print("\n  Solution: Telecharger depuis Kaggle et extraire dans 'data/'")
        return False
    
    print_result("Dataset", True, str(data_path))
    
    # Compter les images
    classes = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    total = 0
    
    for class_name in classes:
        # Gerer l'espace dans 'Viral Pneumonia'
        class_dir = data_path / class_name
        if not class_dir.exists():
            class_dir = data_path / class_name.replace(' ', '_')
        
        images_dir = class_dir / "images"
        if images_dir.exists():
            count = len(list(images_dir.glob("*.png")))
            total += count
            print_result(f"  {class_name}", True, f"{count} images")
        else:
            print_result(f"  {class_name}", False, "images/ non trouve")
    
    print(f"\n  Total: {total} images")
    
    return total > 0


def check_config_module() -> bool:
    """Verifie le module de configuration."""
    print_header("Module Config")
    
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from modules.config import setup_notebook_environment, Paths
        print_result("Import config", True)
        
        # Test basique
        data_available = Paths.check_data_available()
        print_result("Paths.check_data_available()", True, str(data_available))
        
        return True
    except Exception as e:
        print_result("Import config", False, str(e))
        return False


def main():
    """Point d'entree principal."""
    print("\n" + "=" * 60)
    print(" TFE V5 - Verification de l'Installation")
    print("=" * 60)
    
    results = []
    
    # Executer tous les tests
    results.append(("Python", check_python_version()))
    results.append(("Core", check_core_imports()))
    results.append(("Deep Learning", check_deep_learning()))
    results.append(("Dashboard", check_dashboard()))
    results.append(("Structure", check_project_structure()))
    results.append(("Config", check_config_module()))
    results.append(("Donnees", check_data()))
    
    # Resume
    print_header("Resume")
    
    all_passed = True
    for name, passed in results:
        icon = "OK" if passed else "ERREUR"
        print(f"  [{icon}] {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "-" * 60)
    
    if all_passed:
        print("\n  INSTALLATION COMPLETE !")
        print("\n  Prochaines etapes:")
        print("    1. streamlit run app_dashboard.py")
        print("    2. Ouvrir notebooks/00_Setup.ipynb")
        print("\n" + "=" * 60 + "\n")
        return 0
    else:
        print("\n  INSTALLATION INCOMPLETE")
        print("\n  Consultez INSTALLATION.md pour resoudre les problemes.")
        print("\n" + "=" * 60 + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
