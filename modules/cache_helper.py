"""
================================================================================
Cache Helper - Gestion de cache intelligent pour notebooks TFE
================================================================================
Sauvegarde les etapes intermediaires pour eviter les recalculs longs.

Usage:
    from modules.cache_helper import NotebookCache, save_checkpoint, load_checkpoint
    
    cache = NotebookCache("02_Preprocessing")
    
    # Sauvegarder
    save_checkpoint(cache, "step_split", X_train=X_train, y_train=y_train)
    
    # Charger
    data = load_checkpoint(cache, "step_split")
    if data:
        X_train = data['X_train']
================================================================================
"""

import pickle
import numpy as np
from pathlib import Path
import gc
import shutil
from typing import Optional, Dict, Any

# Import config pour les chemins (source unique de verite)
try:
    from modules.config import Paths
except ImportError:
    # Fallback si import depuis le meme dossier
    from config import Paths


class NotebookCache:
    """
    Gestionnaire de cache pour un notebook.
    
    Permet de sauvegarder les resultats intermediaires (arrays numpy, objets)
    pour eviter de recalculer lors des re-executions.
    
    Structure:
        outputs/cache/
            02_preprocessing/
                step_split.npz     # Arrays numpy
                step_split.pkl     # Objets Python
    """
    
    def __init__(self, notebook_name: str, cache_dir: Optional[str] = None):
        """
        Args:
            notebook_name: Nom du notebook (ex: "02_Preprocessing")
            cache_dir: Dossier racine du cache (defaut: Paths.CACHE)
        """
        self.notebook_name = notebook_name
        
        # Normaliser le nom
        self.notebook_id = notebook_name.lower().replace(" ", "_").replace("-", "_")
        
        # Utiliser Paths.CACHE comme source de verite
        if cache_dir:
            self.cache_root = Path(cache_dir)
        else:
            self.cache_root = Paths.CACHE
        
        self.cache_dir = self.cache_root / self.notebook_id
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def get_step_path(self, step_id: str, extension: str = ".npz") -> Path:
        """Chemin du fichier cache pour une etape."""
        return self.cache_dir / f"{step_id}{extension}"
    
    def exists(self, step_id: str) -> bool:
        """Verifie si le cache existe pour cette etape."""
        npz_path = self.get_step_path(step_id, ".npz")
        pkl_path = self.get_step_path(step_id, ".pkl")
        return npz_path.exists() or pkl_path.exists()
    
    def save_arrays(self, step_id: str, **arrays):
        """
        Sauvegarde des arrays numpy.
        
        Args:
            step_id: Identifiant de l'etape
            **arrays: Arrays a sauvegarder (ex: X_train=X_train, y_train=y_train)
        """
        path = self.get_step_path(step_id, ".npz")
        np.savez_compressed(path, **arrays)
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[CACHE] Sauvegarde: {path.name} ({size_mb:.1f} MB)")
    
    def load_arrays(self, step_id: str) -> Optional[Dict[str, np.ndarray]]:
        """
        Charge des arrays numpy depuis le cache.
        
        Returns:
            dict: Dictionnaire {nom: array} ou None si pas de cache
        """
        path = self.get_step_path(step_id, ".npz")
        if not path.exists():
            return None
        
        data = np.load(path)
        result = {key: data[key] for key in data.keys()}
        data.close()
        
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[CACHE] Charge: {path.name} ({size_mb:.1f} MB)")
        return result
    
    def save_object(self, step_id: str, obj: Any, name: str = "data"):
        """
        Sauvegarde un objet Python (dict, list, etc.).
        
        Args:
            step_id: Identifiant de l'etape
            obj: Objet a sauvegarder
            name: Nom de l'objet
        """
        path = self.get_step_path(step_id, ".pkl")
        with open(path, 'wb') as f:
            pickle.dump({name: obj}, f)
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[CACHE] Objet sauvegarde: {path.name} ({size_mb:.1f} MB)")
    
    def load_object(self, step_id: str, name: str = "data") -> Optional[Any]:
        """
        Charge un objet Python depuis le cache.
        
        Returns:
            Objet charge ou None si pas de cache
        """
        path = self.get_step_path(step_id, ".pkl")
        if not path.exists():
            return None
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[CACHE] Objet charge: {path.name} ({size_mb:.1f} MB)")
        return data.get(name)
    
    def save_history(self, history: Dict[str, list], filename: str = "history.pkl"):
        """
        Sauvegarde l'historique d'entrainement.
        
        Args:
            history: Dict avec 'train_loss', 'val_loss', etc.
            filename: Nom du fichier
        """
        path = self.cache_dir / filename
        with open(path, 'wb') as f:
            pickle.dump(history, f)
        print(f"[CACHE] History sauvegarde: {path.name}")
    
    def load_history(self, filename: str = "history.pkl") -> Optional[Dict[str, list]]:
        """Charge l'historique d'entrainement."""
        path = self.cache_dir / filename
        if not path.exists():
            return None
        
        with open(path, 'rb') as f:
            history = pickle.load(f)
        print(f"[CACHE] History charge: {path.name}")
        return history
    
    def clear_step(self, step_id: str):
        """Supprime le cache d'une etape specifique."""
        for ext in [".npz", ".pkl"]:
            path = self.get_step_path(step_id, ext)
            if path.exists():
                path.unlink()
                print(f"[CACHE] Supprime: {path.name}")
    
    def clear_all(self, confirm: bool = False):
        """Supprime tout le cache du notebook."""
        if not confirm:
            print("[ATTENTION] Utilise clear_all(confirm=True) pour confirmer")
            return
        
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            print(f"[CACHE] Tout supprime: {self.cache_dir}")
    
    def list_cache(self) -> Dict[str, float]:
        """
        Liste tous les fichiers en cache.
        
        Returns:
            Dict {filename: size_mb}
        """
        if not self.cache_dir.exists():
            print("[CACHE] Aucun cache")
            return {}
        
        print(f"[CACHE] Contenu de {self.cache_dir}:")
        files = {}
        total_size = 0
        
        for file in sorted(self.cache_dir.glob("*")):
            size_mb = file.stat().st_size / (1024 * 1024)
            total_size += size_mb
            files[file.name] = size_mb
            print(f"  - {file.name}: {size_mb:.1f} MB")
        
        print(f"  Total: {total_size:.1f} MB")
        return files
    
    def free_memory(self):
        """Force la liberation de la memoire."""
        gc.collect()


# =============================================================================
# FONCTIONS RACCOURCIS
# =============================================================================

def save_checkpoint(cache: NotebookCache, step_id: str, **data):
    """
    Sauvegarde un checkpoint (detecte automatiquement arrays vs objets).
    
    Args:
        cache: Instance NotebookCache
        step_id: Identifiant de l'etape
        **data: Donnees a sauvegarder
    
    Example:
        save_checkpoint(cache, "step_split",
                       X_train=X_train,
                       y_train=y_train,
                       class_names=['COVID', 'Normal'])
    """
    # Separer arrays et objets
    arrays = {}
    objects = {}
    
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value
        else:
            objects[key] = value
    
    # Sauvegarder arrays
    if arrays:
        cache.save_arrays(step_id, **arrays)
    
    # Sauvegarder objets
    if objects:
        cache.save_object(step_id, objects, name="objects")
    
    # Liberer memoire
    cache.free_memory()


def load_checkpoint(cache: NotebookCache, step_id: str) -> Optional[Dict[str, Any]]:
    """
    Charge un checkpoint (arrays + objets).
    
    Args:
        cache: Instance NotebookCache
        step_id: Identifiant de l'etape
    
    Returns:
        Dict avec toutes les donnees ou None si pas de cache
    
    Example:
        data = load_checkpoint(cache, "step_split")
        if data:
            X_train = data['X_train']
            class_names = data['class_names']
    """
    if not cache.exists(step_id):
        return None
    
    result = {}
    
    # Charger arrays
    arrays = cache.load_arrays(step_id)
    if arrays:
        result.update(arrays)
    
    # Charger objets
    objects = cache.load_object(step_id, name="objects")
    if objects:
        result.update(objects)
    
    return result if result else None


def clean_all_caches(cache_dir: str = None, confirm: bool = False):
    """
    Nettoie TOUT le dossier cache (tous les notebooks).
    
    Args:
        cache_dir: Dossier racine du cache
        confirm: Mettre True pour confirmer
    """
    if not confirm:
        print("[ATTENTION] Utilise clean_all_caches(confirm=True) pour confirmer")
        return
    
    if cache_dir is None:
        cache_dir = Paths.CACHE
    
    cache_path = Path(cache_dir)
    if cache_path.exists():
        shutil.rmtree(cache_path)
        print(f"[CACHE] Tout supprime: {cache_path}")
    else:
        print("[CACHE] Aucun cache a supprimer")


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    # Test
    cache = NotebookCache("00_test")
    
    print("\n=== SAUVEGARDE ===")
    X_train = np.random.rand(100, 299, 299)
    y_train = np.random.randint(0, 4, 100)
    class_names = ["COVID", "Normal", "Lung_Opacity", "Viral Pneumonia"]
    
    save_checkpoint(cache, "step_test",
                   X_train=X_train,
                   y_train=y_train,
                   class_names=class_names)
    
    # Liberer
    del X_train, y_train
    cache.free_memory()
    
    print("\n=== CHARGEMENT ===")
    data = load_checkpoint(cache, "step_test")
    if data:
        print(f"X_train shape: {data['X_train'].shape}")
        print(f"Classes: {data['class_names']}")
    
    print("\n=== LISTE ===")
    cache.list_cache()
    
    print("\n=== NETTOYAGE ===")
    cache.clear_all(confirm=True)
    
    print("\n[OK] Test cache reussi")
