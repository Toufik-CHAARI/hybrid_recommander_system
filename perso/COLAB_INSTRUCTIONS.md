# 🚀 Instructions Google Colab - Génération des Recommandations

## 📋 Vue d'ensemble

Ce guide vous explique comment générer toutes les recommandations dans Google Colab et les préparer pour le déploiement Azure Functions.

## 🔄 Workflow Complet

### 1. Préparation dans Google Colab

1. **Uploadez vos modèles** dans Colab:
   ```
   data/
   ├── models/
   │   ├── user_item_matrix.parquet
   │   ├── user_similarity.parquet
   │   ├── id_mappings.json
   │   ├── articles_metadata.csv
   │   └── articles_embeddings.pickle
   ```

2. **Uploadez le script de génération**:
   - Copiez le contenu de `generate_recommendations_colab.py`
   - Ou uploadez le fichier directement

3. **Installez les dépendances**:
   ```python
   !pip install pandas numpy scikit-learn scipy joblib tqdm
   ```

### 2. Exécution du Script

```python
# Exécutez le script de génération
exec(open('generate_recommendations_colab.py').read())
```

**Temps estimé**: 4-6 heures pour 27,911 utilisateurs

### 3. Téléchargement

1. **Téléchargez le fichier généré**:
   - `full_recommendations.json` (~50MB)

2. **Copiez vers votre projet local**:
   ```bash
   cp full_recommendations.json /path/to/azure_function_json/
   ```

### 4. Déploiement

```bash
# Vérifiez que le fichier est présent
make status

# Préparez le déploiement
make deploy-production

# Déployez vers Azure
cd azure_function_production
func azure functionapp publish <your-function-app-name>
```

## 📊 Structure du Fichier JSON

Le fichier `full_recommendations.json` contient:

```json
{
  "0": {
    "user_clicks": 0,
    "recommendations": {
      "content": [...],
      "collab": [...],
      "hybrid": [...]
    },
    "weights": {
      "alpha": 1.0,
      "beta": 0.0
    }
  },
  "1": {
    "user_clicks": 2,
    "recommendations": {
      "content": [...],
      "collab": [...],
      "hybrid": [...]
    },
    "weights": {
      "alpha": 0.943,
      "beta": 0.057
    }
  }
}
```

## 🎯 Avantages de Colab

- **GPU/TPU**: Accélération des calculs
- **Mémoire**: 12-16GB RAM disponible
- **Stockage**: 100GB+ d'espace disque
- **Gratuit**: Pas de coût pour l'utilisation

## ⚠️ Points d'Attention

1. **Sauvegarde**: Colab peut se déconnecter, sauvegardez régulièrement
2. **Temps**: Le processus prend plusieurs heures
3. **Taille**: Le fichier final fait ~50MB
4. **Format**: Utilisez le format compact pour réduire la taille

## 🔧 Optimisations Colab

```python
# Désactivez les warnings pour un output plus propre
import warnings
warnings.filterwarnings('ignore')

# Utilisez tqdm pour le suivi de progression
from tqdm import tqdm

# Sauvegardez périodiquement (optionnel)
if i % 5000 == 0:
    with open(f'backup_recommendations_{i}.json', 'w') as f:
        json.dump(all_recommendations, f)
```

## 📈 Monitoring

Le script affiche:
- Progression en temps réel
- Temps estimé restant
- Statistiques finales
- Instructions de téléchargement

## 🚨 En cas de Problème

1. **Interruption**: Redémarrez et reprenez depuis la sauvegarde
2. **Mémoire**: Réduisez le batch size ou utilisez un runtime plus puissant
3. **Erreurs**: Vérifiez que tous les modèles sont présents

## ✅ Vérification

Après génération, vérifiez:
- [ ] Fichier `full_recommendations.json` créé
- [ ] Taille ~50MB
- [ ] 27,911 utilisateurs dans le fichier
- [ ] Structure JSON correcte
- [ ] Fichier téléchargé et copié localement
