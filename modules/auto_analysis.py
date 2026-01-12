"""
================================================================================
Auto Analysis - Analyse automatique des resultats et generation d'alertes
================================================================================
TFE V5 - Master AI & Data Science

Usage:
    from modules.auto_analysis import AutoAnalyzer
    
    analyzer = AutoAnalyzer(exporter)
    analyzer.analyze_class_balance(class_counts)
    analyzer.analyze_metrics(metrics)
    analyzer.print_summary()
================================================================================
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum


class AlertLevel(Enum):
    """Niveaux d'alerte"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    SUCCESS = "success"


@dataclass
class Alert:
    """Alerte generee par l'analyse"""
    level: AlertLevel
    title: str
    message: str
    category: str = "general"


class AutoAnalyzer:
    """
    Analyseur automatique de resultats.
    
    Analyse les metriques, distributions, et genere des alertes
    intelligentes pour guider l'utilisateur.
    """
    
    def __init__(self, exporter_or_name):
        """
        Args:
            exporter_or_name: IncrementalExporter ou nom du notebook (str)
        """
        if isinstance(exporter_or_name, str):
            self.notebook_name = exporter_or_name
            self.exporter = None
        else:
            self.exporter = exporter_or_name
            self.notebook_name = getattr(exporter_or_name, 'notebook_name', 'Unknown')
        
        self.alerts: List[Alert] = []
    
    # =========================================================================
    # ANALYSE DES METRIQUES
    # =========================================================================
    
    def analyze_metrics(self, metrics: Dict[str, Any]) -> List[Alert]:
        """
        Analyse les metriques et genere des alertes.
        
        Args:
            metrics: Dictionnaire de metriques
        
        Returns:
            Liste d'alertes
        """
        alerts = []
        
        # Analyse accuracy
        if 'accuracy' in metrics:
            acc = self._extract_value(metrics['accuracy'])
            if acc is not None:
                if acc >= 0.95:
                    alerts.append(Alert(
                        AlertLevel.SUCCESS,
                        "Excellente Accuracy",
                        f"Accuracy de {acc:.1%} - Performance exceptionnelle",
                        "performance"
                    ))
                elif acc >= 0.85:
                    alerts.append(Alert(
                        AlertLevel.SUCCESS,
                        "Bonne Accuracy",
                        f"Accuracy de {acc:.1%} - Resultat satisfaisant",
                        "performance"
                    ))
                elif acc >= 0.70:
                    alerts.append(Alert(
                        AlertLevel.WARNING,
                        "Accuracy Moyenne",
                        f"Accuracy de {acc:.1%} - Peut etre amelioree",
                        "performance"
                    ))
                else:
                    alerts.append(Alert(
                        AlertLevel.ERROR,
                        "Accuracy Faible",
                        f"Accuracy de {acc:.1%} - Performance insuffisante",
                        "performance"
                    ))
        
        # Analyse F1-score
        f1_key = 'f1_score' if 'f1_score' in metrics else 'f1_macro'
        if f1_key in metrics:
            f1 = self._extract_value(metrics[f1_key])
            if f1 is not None and f1 < 0.70:
                alerts.append(Alert(
                    AlertLevel.WARNING,
                    "F1-Score Faible",
                    f"F1-Score de {f1:.1%} - Verifier l'equilibre des classes",
                    "performance"
                ))
        
        # Analyse equilibre Precision/Recall
        precision = self._extract_value(metrics.get('precision') or metrics.get('precision_macro'))
        recall = self._extract_value(metrics.get('recall') or metrics.get('recall_macro'))
        
        if precision is not None and recall is not None:
            diff = abs(precision - recall)
            if diff > 0.10:
                alerts.append(Alert(
                    AlertLevel.WARNING,
                    "Desequilibre Precision/Recall",
                    f"Ecart de {diff:.1%} - Verifier les seuils de classification",
                    "balance"
                ))
        
        # Analyse overfitting
        train_acc = self._extract_value(metrics.get('train_accuracy'))
        val_acc = self._extract_value(metrics.get('val_accuracy') or metrics.get('accuracy'))
        
        if train_acc is not None and val_acc is not None:
            gap = train_acc - val_acc
            if gap > 0.10:
                alerts.append(Alert(
                    AlertLevel.WARNING,
                    "Risque d'Overfitting",
                    f"Ecart train/val de {gap:.1%} - Augmenter la regularisation",
                    "training"
                ))
        
        self.alerts.extend(alerts)
        return alerts
    
    # =========================================================================
    # ANALYSE DU DATASET
    # =========================================================================
    
    def analyze_class_balance(self, class_distribution: Dict[str, int], 
                               threshold_ratio: float = 5.0) -> List[Alert]:
        """
        Analyse la distribution des classes.
        
        Args:
            class_distribution: Distribution {classe: nombre}
            threshold_ratio: Ratio au-dela duquel alerter
        
        Returns:
            Liste d'alertes
        """
        alerts = []
        
        if not class_distribution:
            return alerts
        
        counts = list(class_distribution.values())
        total = sum(counts)
        
        min_count = min(counts)
        max_count = max(counts)
        ratio = max_count / min_count if min_count > 0 else float('inf')
        
        max_class = max(class_distribution, key=class_distribution.get)
        min_class = min(class_distribution, key=class_distribution.get)
        
        if ratio > 10:
            alert = Alert(
                AlertLevel.ERROR,
                "Desequilibre Severe",
                f"Ratio {ratio:.1f}:1 entre {max_class} et {min_class} - Utiliser class weights ou resampling",
                "dataset"
            )
        elif ratio > threshold_ratio:
            alert = Alert(
                AlertLevel.WARNING,
                "Desequilibre Notable",
                f"Ratio {ratio:.1f}:1 - Considerer class_weight='balanced'",
                "dataset"
            )
        elif ratio > 2:
            alert = Alert(
                AlertLevel.INFO,
                "Leger Desequilibre",
                f"Ratio {ratio:.1f}:1 - Acceptable mais surveiller",
                "dataset"
            )
        else:
            alert = Alert(
                AlertLevel.SUCCESS,
                "Dataset Equilibre",
                f"Ratio {ratio:.1f}:1 - Distribution optimale",
                "dataset"
            )
        
        alerts.append(alert)
        self.alerts.append(alert)
        
        # Exporter l'alerte si exporter disponible
        if self.exporter and alert.level in [AlertLevel.WARNING, AlertLevel.ERROR]:
            self.exporter.add_alert(
                alert.title,
                alert.level.value,
                alert.message
            )
        
        # Detecte classes sous-representees
        for class_name, count in class_distribution.items():
            percentage = count / total
            if percentage < 0.05:
                sub_alert = Alert(
                    AlertLevel.WARNING,
                    f"Classe {class_name} Sous-Representee",
                    f"Seulement {percentage:.1%} du dataset",
                    "dataset"
                )
                alerts.append(sub_alert)
                self.alerts.append(sub_alert)
        
        return alerts
    
    def analyze_dataset(self, class_distribution: Dict[str, int]) -> List[Alert]:
        """Alias pour analyze_class_balance."""
        return self.analyze_class_balance(class_distribution)
    
    def analyze_dataset_size(self, total_images: int) -> tuple:
        """
        Analyse la taille du dataset.
        
        Args:
            total_images: Nombre total d'images
        
        Returns:
            tuple: (level, message)
        """
        if total_images >= 20000:
            level = "success"
            message = f"Dataset de taille excellente: {total_images:,} images - Ideal pour le Deep Learning"
        elif total_images >= 10000:
            level = "success"
            message = f"Dataset de bonne taille: {total_images:,} images - Suffisant pour l'entrainement"
        elif total_images >= 1000:
            level = "info"
            message = f"Dataset de taille acceptable: {total_images:,} images - Prevoir augmentation de donnees"
        else:
            level = "warning"
            message = f"Dataset petit: {total_images:,} images - Transfer learning fortement recommande"
        
        alert_level = {
            'success': AlertLevel.SUCCESS,
            'info': AlertLevel.INFO,
            'warning': AlertLevel.WARNING,
            'error': AlertLevel.ERROR
        }[level]
        
        self.alerts.append(Alert(
            alert_level,
            "Taille du Dataset",
            message,
            "dataset"
        ))
        
        return level, message
    
    def analyze_dimensions(self, unique_dims: set, expected_dim: tuple = None) -> List[Alert]:
        """
        Analyse les dimensions des images.
        
        Args:
            unique_dims: Set des dimensions uniques
            expected_dim: Dimension attendue (optionnel)
        
        Returns:
            Liste d'alertes
        """
        alerts = []
        
        if len(unique_dims) == 1:
            dim = list(unique_dims)[0]
            alert = Alert(
                AlertLevel.SUCCESS,
                "Dimensions Uniformes",
                f"Toutes les images: {dim[0]}x{dim[1]}",
                "preprocessing"
            )
        else:
            alert = Alert(
                AlertLevel.WARNING,
                "Dimensions Variables",
                f"{len(unique_dims)} dimensions differentes - Redimensionnement necessaire",
                "preprocessing"
            )
        
        alerts.append(alert)
        self.alerts.append(alert)
        return alerts
    
    def analyze_split_distribution(self, y_train, y_val, y_test, 
                                    classes: List[str] = None) -> tuple:
        """
        Analyse la distribution train/val/test.
        
        Args:
            y_train: Labels train
            y_val: Labels validation
            y_test: Labels test
            classes: Liste des noms de classes
        
        Returns:
            tuple: (level, message)
        """
        train_size = len(y_train) if hasattr(y_train, '__len__') else 0
        val_size = len(y_val) if hasattr(y_val, '__len__') else 0
        test_size = len(y_test) if hasattr(y_test, '__len__') else 0
        
        total = train_size + val_size + test_size
        
        if total == 0:
            return "error", "Aucune donnee dans les splits"
        
        train_pct = train_size / total
        val_pct = val_size / total
        test_pct = test_size / total
        
        if 0.60 <= train_pct <= 0.80 and 0.10 <= val_pct <= 0.20 and 0.10 <= test_pct <= 0.20:
            level = "success"
            message = f"Split optimal: Train {train_pct:.0%}, Val {val_pct:.0%}, Test {test_pct:.0%}"
        elif train_pct < 0.60:
            level = "warning"
            message = f"Set d'entrainement petit: {train_pct:.0%} (recommande: 60-80%)"
        else:
            level = "success"
            message = f"Distribution acceptable: Train {train_pct:.0%}, Val {val_pct:.0%}, Test {test_pct:.0%}"
        
        alert_level = {
            'success': AlertLevel.SUCCESS,
            'info': AlertLevel.INFO,
            'warning': AlertLevel.WARNING,
            'error': AlertLevel.ERROR
        }[level]
        
        self.alerts.append(Alert(
            alert_level,
            "Distribution Train/Val/Test",
            message,
            "split"
        ))
        
        return level, message
    
    # =========================================================================
    # ANALYSE VALIDATION BIAIS
    # =========================================================================
    
    def analyze_bias_delta(self, model_name: str, accuracy_raw: float, 
                           accuracy_masked: float, threshold: float = 3.0) -> Alert:
        """
        Analyse le delta brut/masque pour la validation biais.
        
        Args:
            model_name: Nom du modele
            accuracy_raw: Accuracy images brutes
            accuracy_masked: Accuracy images masquees
            threshold: Seuil de robustesse (defaut: 3%)
        
        Returns:
            Alert
        """
        delta = accuracy_masked - accuracy_raw
        
        if abs(delta) <= threshold:
            alert = Alert(
                AlertLevel.SUCCESS,
                f"{model_name} - Robuste au Biais",
                f"Delta: {delta:+.2f}% - Le modele detecte les vraies pathologies",
                "bias"
            )
        else:
            alert = Alert(
                AlertLevel.WARNING,
                f"{model_name} - Sensible au Biais",
                f"Delta: {delta:+.2f}% - Le modele s'appuie peut-etre sur des artefacts",
                "bias"
            )
        
        self.alerts.append(alert)
        return alert
    
    # =========================================================================
    # AFFICHAGE
    # =========================================================================
    
    def print_alerts(self):
        """Affiche toutes les alertes."""
        if not self.alerts:
            print("[OK] Aucune alerte")
            return
        
        print("\n" + "=" * 60)
        print(" ANALYSE AUTOMATIQUE")
        print("=" * 60)
        
        for alert in self.alerts:
            icon = {
                AlertLevel.SUCCESS: "[OK]",
                AlertLevel.INFO: "[INFO]",
                AlertLevel.WARNING: "[!!]",
                AlertLevel.ERROR: "[ERREUR]"
            }.get(alert.level, "-")
            
            print(f"\n{icon} {alert.title}")
            print(f"    {alert.message}")
        
        print("\n" + "=" * 60)
    
    def get_summary(self) -> Dict[str, int]:
        """Retourne un resume des alertes."""
        summary = {
            'success': 0,
            'info': 0,
            'warning': 0,
            'error': 0
        }
        
        for alert in self.alerts:
            summary[alert.level.value] += 1
        
        return summary
    
    def print_summary(self):
        """Affiche un resume des alertes."""
        summary = self.get_summary()
        
        print("\nRESUME DES ALERTES")
        print("=" * 40)
        
        total = sum(summary.values())
        
        if total == 0:
            print("[OK] Aucune alerte")
            return
        
        icons = {
            'success': '[OK]',
            'info': '[INFO]',
            'warning': '[!!]',
            'error': '[ERREUR]'
        }
        
        for level, count in summary.items():
            if count > 0:
                icon = icons.get(level, '-')
                print(f"  {icon} {level.upper():8s}: {count}")
        
        print(f"\n  TOTAL: {total} alerte(s)")
        print("=" * 40)
    
    def clear(self):
        """Efface toutes les alertes."""
        self.alerts = []
    
    # =========================================================================
    # UTILITAIRES
    # =========================================================================
    
    @staticmethod
    def _extract_value(metric: Any) -> Optional[float]:
        """Extrait la valeur d'une metrique."""
        if isinstance(metric, dict) and 'value' in metric:
            return float(metric['value'])
        elif isinstance(metric, (int, float)):
            return float(metric)
        return None


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    analyzer = AutoAnalyzer("00_Test")
    
    # Test metriques
    metrics = {
        'accuracy': 0.947,
        'precision_macro': 0.93,
        'recall_macro': 0.91,
        'f1_macro': 0.92,
        'train_accuracy': 0.98,
        'val_accuracy': 0.947
    }
    
    analyzer.analyze_metrics(metrics)
    
    # Test dataset
    class_dist = {
        'COVID': 3570,
        'Lung_Opacity': 6012,
        'Normal': 10191,
        'Viral Pneumonia': 1338
    }
    
    analyzer.analyze_class_balance(class_dist)
    analyzer.analyze_dataset_size(sum(class_dist.values()))
    
    # Test biais
    analyzer.analyze_bias_delta("ResNet50", 94.79, 92.32)
    
    # Affiche
    analyzer.print_alerts()
    analyzer.print_summary()
    
    print("\n[OK] Test auto_analysis reussi")
