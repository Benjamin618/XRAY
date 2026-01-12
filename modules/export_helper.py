"""
Export incrémental des résultats des notebooks vers JSON
Version avec team_info integration (MODIFICATION MINIMALE)
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt


def load_team_info() -> Dict[str, Any]:
    """
    Charge les informations de l'équipe depuis team_info.json
    
    Returns:
        Dict contenant les infos projet/équipe ou dict vide si absent
    """
    try:
        # Chercher team_info.json à la racine du projet
        team_file = Path(__file__).parent.parent / 'team_info.json'
        
        if team_file.exists():
            with open(team_file, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        pass
    
    return {}


class NumpyEncoder(json.JSONEncoder):
    """Encoder JSON pour types NumPy"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class IncrementalExporter:
    """
    Exporte les résultats de manière incrémentale
    """
    
    def __init__(self, notebook_name: str, output_dir: Path):
        """
        Args:
            notebook_name: Nom du notebook (ex: "02_Preprocessing")
            output_dir: Dossier de sortie
        """
        self.notebook_name = notebook_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Dossier plots dédié
        self.plots_dir = self.output_dir.parent.parent / "figures" / self.output_dir.name
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        self.output_file = self.output_dir / "results.json"
        
        # Structure des résultats
        self.results = {
            'notebook': notebook_name,
            'timestamp': datetime.now().isoformat(),
            'sections': [],
            'metrics': {},
            'figures': [],
            'comparisons': []
        }
        
        print(f"📝 Exporter initialisé: {self.output_file}")
    
    def add_section(self, title: str, content: str):
        """Ajoute une section de texte"""
        self.results['sections'].append({
            'type': 'text',
            'title': title,
            'content': content
        })
        self._save()
    
    def add_text(self, title: str, content: str):
        """Alias de add_section pour compatibilité"""
        self.add_section(title, content)
    
    def add_metric(self, name: str, value: Any, unit: str = "", description: str = ""):
        """Ajoute une métrique"""
        self.results['metrics'][name] = {
            'value': value,
            'unit': unit,
            'description': description,
            'timestamp': datetime.now().isoformat()
        }
        self._save()
    
    def add_metrics_dict(self, metrics: Dict[str, Any]):
        """Ajoute un dictionnaire de métriques"""
        for name, value in metrics.items():
            if isinstance(value, dict) and 'value' in value:
                self.add_metric(name, value['value'], value.get('unit', ''))
            else:
                self.add_metric(name, value)
    
    def add_metric_with_comparison(self, metric_name: str, value: float, 
                                    model_name: str, unit: str = "%",
                                    custom_comment: str = ""):
        """
        Ajoute une metrique avec comparaison automatique aux valeurs attendues.
        
        Args:
            metric_name: Nom standardise (utiliser MetricNames.XXX)
            value: Valeur reelle obtenue
            model_name: Nom du modele pour comparaison (ex: "RESNET50")
            unit: Unite (defaut: "%")
            custom_comment: Commentaire personnalise (remplace l'auto-genere)
        
        Example:
            exporter.add_metric_with_comparison(
                MetricNames.ACCURACY_TEST, 
                94.79, 
                "RESNET50"
            )
        """
        # Import ici pour eviter import circulaire
        try:
            from modules.config import ExpectedResults
        except ImportError:
            from config import ExpectedResults
        
        # Comparer avec valeur attendue
        comparison = ExpectedResults.compare(model_name, metric_name, value)
        
        # Generer commentaire
        if custom_comment:
            comment = custom_comment
        elif comparison["expected"] is not None:
            comment = ExpectedResults.generate_comment(model_name, metric_name, value)
        else:
            comment = ""
        
        # Stocker la metrique enrichie
        self.results['metrics'][metric_name] = {
            'value': value,
            'unit': unit,
            'description': comment,
            'expected': comparison.get("expected"),
            'tolerance': comparison.get("tolerance"),
            'delta': comparison.get("delta"),
            'status': comparison.get("status"),
            'within_tolerance': comparison.get("within_tolerance"),
            'source': comparison.get("source", ""),
            'model': model_name,
            'timestamp': datetime.now().isoformat()
        }
        self._save()
        
        # Afficher le resultat
        status_icon = {
            "success": "✅",
            "ok": "✅", 
            "above": "🎯",
            "below": "⚠️",
            "no_reference": "ℹ️"
        }.get(comparison.get("status"), "")
        
        if comparison["expected"] is not None:
            print(f"{status_icon} {metric_name}: {value:.2f}{unit} "
                  f"(attendu: {comparison['expected']:.1f}{unit}, "
                  f"delta: {comparison['delta']:+.2f}{unit})")
        else:
            print(f"ℹ️ {metric_name}: {value:.2f}{unit}")
    
    def add_figure(self, fig_path: Path, title: str = "", description: str = ""):
        """Ajoute une référence à une figure"""
        self.results['figures'].append({
            'path': str(fig_path.relative_to(self.output_dir.parent.parent)),
            'title': title,
            'description': description
        })
        self._save()
    
    def add_table(self, title: str, data: List[Dict], description: str = ""):
        """Ajoute un tableau de données"""
        self.results['sections'].append({
            'type': 'table',
            'title': title,
            'description': description,
            'data': data
        })
        self._save()
    
    def add_alert(self, title: str, level: str, message: str):
        """
        Ajoute une alerte
        
        Args:
            title: Titre de l'alerte
            level: Niveau (info, warning, error, success)
            message: Message de l'alerte
        """
        self.results['sections'].append({
            'type': 'alert',
            'title': title,
            'level': level,
            'message': message
        })
        self._save()
    
    def add_code(self, title: str, code: str, language: str = "python"):
        """Ajoute un bloc de code"""
        self.results['sections'].append({
            'type': 'code',
            'title': title,
            'code': code,
            'language': language
        })
        self._save()
    
    def save_figure(self, fig: plt.Figure, filename: str, title: str = "", 
                    description: str = "", dpi: int = 150):
        """
        Sauvegarde une figure matplotlib et l'ajoute aux résultats
        
        Args:
            fig: Figure matplotlib
            filename: Nom du fichier (avec extension)
            title: Titre de la figure
            description: Description
            dpi: Résolution
        """
        # Détermine le dossier figures
        figures_dir = self.output_dir.parent.parent / "figures" / self.output_dir.name
        figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarde
        fig_path = figures_dir / filename
        fig.savefig(fig_path, dpi=dpi, bbox_inches='tight')
        
        # Ajoute aux résultats
        self.add_figure(fig_path, title, description)
        
        print(f"💾 Figure sauvegardée: {filename}")
        
        return fig_path
    
    def add_plot(self, title: str, fig: plt.Figure, description: str = "", 
                 filename: str = None, dpi: int = 150):
        """
        Alias de save_figure avec paramètres réorganisés pour compatibilité
        
        Args:
            title: Titre du plot
            fig: Figure matplotlib
            description: Description
            filename: Nom du fichier (auto-généré si None)
            dpi: Résolution
        """
        # Génère un nom de fichier si non fourni
        if filename is None:
            # Crée un nom basé sur le titre
            import re
            safe_title = re.sub(r'[^\w\s-]', '', title)
            safe_title = re.sub(r'[-\s]+', '_', safe_title.strip()).lower()
            filename = f"{safe_title}.png"
        
        return self.save_figure(fig, filename, title, description, dpi)
    
    def _save(self):
        """Sauvegarde les résultats dans le fichier JSON et génère rapport.md"""
        try:
            with open(self.output_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, cls=NumpyEncoder, ensure_ascii=False)
            
            # Génère automatiquement le rapport markdown à chaque sauvegarde
            self._generate_markdown_report()
            
        except Exception as e:
            print(f"⚠️  Erreur sauvegarde résultats: {e}")
    
    def finalize(self):
        """Finalise l'export et génère rapport markdown"""
        self.results['completed_at'] = datetime.now().isoformat()
        self._save()
        
        # Génère automatiquement rapport.md
        self._generate_markdown_report()
        
        print(f"✅ Résultats exportés: {self.output_file}")
    
    def _generate_markdown_report(self):
        """Génère automatiquement un rapport.md à partir des résultats"""
        try:
            md_file = self.output_dir / "rapport.md"
            
            # Charger team_info pour footer
            team_info = load_team_info()
            
            with open(md_file, 'w', encoding='utf-8') as f:
                # Titre
                f.write(f"# {self.notebook_name}\n\n")
                f.write(f"**Date** : {datetime.now().strftime('%d/%m/%Y %H:%M')}\n\n")
                f.write("---\n\n")
                
                # Métriques
                if self.results.get('metrics'):
                    f.write("## 📊 Métriques\n\n")
                    for name, data in self.results['metrics'].items():
                        if isinstance(data, dict):
                            value = data.get('value', data)
                            unit = data.get('unit', '')
                            desc = data.get('description', '')
                        else:
                            value = data
                            unit = ''
                            desc = ''
                        
                        # Formate la valeur
                        if isinstance(value, float):
                            if value < 1:
                                formatted = f"{value:.2%}"
                            else:
                                formatted = f"{value:.2f}"
                        else:
                            formatted = str(value)
                        
                        f.write(f"- **{name}** : {formatted}{unit}")
                        if desc:
                            f.write(f" - {desc}")
                        f.write("\n")
                    f.write("\n")
                
                # Sections
                if self.results.get('sections'):
                    f.write("## 📝 Détails\n\n")
                    for section in self.results['sections']:
                        sec_type = section.get('type', 'text')
                        title = section.get('title', '')
                        
                        if sec_type == 'text':
                            f.write(f"### {title}\n\n")
                            f.write(f"{section.get('content', '')}\n\n")
                        
                        elif sec_type == 'alert':
                            level = section.get('level', 'info')
                            emoji = {'info': 'ℹ️', 'warning': '⚠️', 'error': '❌', 'success': '✅'}.get(level, 'ℹ️')
                            f.write(f"{emoji} **{title}**\n\n")
                            f.write(f"{section.get('message', '')}\n\n")
                        
                        elif sec_type == 'table':
                            f.write(f"### {title}\n\n")
                            if section.get('description'):
                                f.write(f"{section['description']}\n\n")
                            # Tableau simple
                            data = section.get('data', [])
                            if data and len(data) > 0:
                                # Headers
                                headers = list(data[0].keys())
                                f.write("| " + " | ".join(headers) + " |\n")
                                f.write("|" + "|".join(["---" for _ in headers]) + "|\n")
                                # Rows
                                for row in data:
                                    f.write("| " + " | ".join(str(row.get(h, '')) for h in headers) + " |\n")
                            f.write("\n")
                        
                        elif sec_type == 'code':
                            lang = section.get('language', 'python')
                            f.write(f"### {title}\n\n")
                            f.write(f"```{lang}\n")
                            f.write(f"{section.get('code', '')}\n")
                            f.write("```\n\n")
                
                # Figures
                if self.results.get('figures'):
                    f.write("## 📊 Figures\n\n")
                    for fig in self.results['figures']:
                        title = fig.get('title', '')
                        desc = fig.get('description', '')
                        path = fig.get('path', '')
                        
                        if title:
                            f.write(f"### {title}\n\n")
                        if desc:
                            f.write(f"{desc}\n\n")
                        if path:
                            f.write(f"![{title}]({path})\n\n")
                
                # Comparaisons
                if self.results.get('comparisons'):
                    f.write("## 🔄 Comparaisons\n\n")
                    for comp in self.results['comparisons']:
                        f.write(f"### {comp.get('title', '')}\n\n")
                        if comp.get('description'):
                            f.write(f"{comp['description']}\n\n")
                        
                        models = comp.get('models', [])
                        if models:
                            f.write("| Modèle | Métriques |\n")
                            f.write("|--------|----------|\n")
                            for model in models:
                                name = model.get('name', 'N/A')
                                metrics_str = ", ".join([f"{k}: {v}" for k, v in model.items() if k != 'name'])
                                f.write(f"| {name} | {metrics_str} |\n")
                            f.write("\n")
                
                # AJOUT DU FOOTER ÉQUIPE (MODE DÉFENSIF)
                if team_info:
                    f.write("---\n\n")
                    f.write("## 👥 À propos\n\n")
                    
                    # Équipe
                    if team_info.get('team', {}).get('members'):
                        f.write("**Équipe** :\n")
                        for member in team_info['team']['members']:
                            name = member.get('name', '')
                            role = member.get('role', '')
                            if name and role:
                                f.write(f"- {name} ({role})\n")
                            elif name:
                                f.write(f"- {name}\n")
                        f.write("\n")
                    
                    # Superviseur
                    if team_info.get('team', {}).get('supervisor'):
                        supervisor = team_info['team']['supervisor']
                        name = supervisor.get('name', '')
                        role = supervisor.get('role', '')
                        if name and role:
                            f.write(f"**Encadrant** : {name} - {role}\n\n")
                        elif name:
                            f.write(f"**Encadrant** : {name}\n\n")
                    
                    # Projet
                    if team_info.get('project'):
                        proj = team_info['project']
                        if proj.get('program'):
                            f.write(f"**Programme** : {proj['program']}\n")
                        if proj.get('year') or proj.get('promotion'):
                            year = proj.get('year', proj.get('promotion', ''))
                            f.write(f"**Année** : {year}\n")
            
            print(f"📄 Rapport markdown créé: {md_file.name}")
            
        except Exception as e:
            print(f"⚠️  Erreur génération rapport markdown: {e}")
            # Continue sans bloquer - le JSON est déjà sauvegardé
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Retourne un résumé de l'export
        
        Returns:
            Dict avec statistiques (nombre de sections, métriques, figures, etc.)
        """
        return {
            'notebook': self.notebook_name,
            'sections': len(self.results.get('sections', [])),
            'metrics': len(self.results.get('metrics', {})),
            'figures': len(self.results.get('figures', [])),
            'comparisons': len(self.results.get('comparisons', [])),
            'output_file': str(self.output_file)
        }
    
    def print_summary(self):
        """Affiche un résumé formaté de l'export"""
        summary = self.get_summary()
        
        print("\n" + "=" * 60)
        print("📊 RÉSUMÉ DE L'EXPORT")
        print("=" * 60)
        print(f"📓 Notebook: {summary['notebook']}")
        print(f"📝 Sections: {summary['sections']}")
        print(f"📈 Métriques: {summary['metrics']}")
        print(f"📊 Figures: {summary['figures']}")
        print(f"🔄 Comparaisons: {summary['comparisons']}")
        print(f"💾 Fichier: {summary['output_file']}")
        print("=" * 60)
    
    def add_comparison(self, title: str, models: List[Dict], description: str = ""):
        """
        Ajoute une comparaison de modèles
        
        Args:
            title: Titre de la comparaison
            models: Liste de dicts avec infos des modèles
                    Ex: [{'name': 'RF', 'accuracy': 0.75}, {'name': 'CNN', 'accuracy': 0.89}]
            description: Description de la comparaison
        """
        self.results['comparisons'].append({
            'title': title,
            'models': models,
            'description': description,
            'timestamp': datetime.now().isoformat()
        })
        self._save()


def init_incremental_export(notebook_name: str, output_dir: Optional[Path] = None) -> IncrementalExporter:
    """
    Initialise l'export incrémental
    
    Args:
        notebook_name: Nom du notebook
        output_dir: Dossier de sortie (optionnel, auto-détecté si None)
    
    Returns:
        IncrementalExporter
    """
    # Si pas d'output_dir fourni, utilise DOCS_AUTO
    if output_dir is None:
        from modules.config import Paths
        # Normalise le nom du notebook pour créer le sous-répertoire
        import re
        import unicodedata
        
        normalized = unicodedata.normalize('NFKD', notebook_name)
        normalized = normalized.encode('ASCII', 'ignore').decode('ASCII')
        clean_name = re.sub(r'[^\w\s-]', '', normalized)
        clean_name = re.sub(r'[-\s]+', '_', clean_name.strip())
        clean_name = clean_name.lower()
        
        # Exporte vers docs_auto/nom_notebook/ pour que le dashboard le trouve
        output_dir = Paths.DOCS_AUTO / clean_name
        output_dir.mkdir(parents=True, exist_ok=True)
    
    return IncrementalExporter(notebook_name, output_dir)


if __name__ == '__main__':
    # Test
    exporter = init_incremental_export("00_Test")
    
    exporter.add_section("Introduction", "Ceci est un test")
    exporter.add_metric("accuracy", 0.95, "%")
    exporter.add_metrics_dict({
        'precision': 0.93,
        'recall': 0.91,
        'f1_score': 0.92
    })
    
    exporter.finalize()
    
    print("\n✅ Test export réussi")