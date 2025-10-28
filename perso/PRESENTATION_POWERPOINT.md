# 📊 Présentation PowerPoint - Système de Recommandation Collaborative

## 🎯 **Slide 1 : Page de titre**
**Titre principal :** Système de Recommandation Collaborative  
**Sous-titre :** Filtrage collaboratif pour articles de presse avec approche hybride adaptative  
**Auteur :** [Votre nom]  
**Date :** [Date de présentation]  
**Technologies :** Python, Azure Functions, Scikit-learn, Pandas  

---

## 🎯 **Slide 2 : Contexte et problématique**

### **Problématique**
- **Cold Start Problem** : Comment recommander des articles aux nouveaux utilisateurs ?
- **Diversité des préférences** : Chaque utilisateur a des goûts différents
- **Volume de données** : 322,897 utilisateurs × 46,033 articles
- **Temps réel** : Besoin de recommandations rapides et pertinentes

### **Objectifs**
- ✅ Recommandations personnalisées pour tous les utilisateurs
- ✅ Gestion intelligente des nouveaux utilisateurs
- ✅ Système scalable et performant
- ✅ Déploiement en production sur Azure

---

## 🎯 **Slide 3 : Architecture générale**

### **Vue d'ensemble du système**
```
[Données de clics] → [Google Colab] → [Modèles ML] → [Azure Blob Storage]
                                                           ↓
[API Azure Functions] ← [Algorithmes de recommandation] ← [Modèles]
         ↓
[Applications clientes]
```

### **Composants principaux**
- **Pipeline de données** : Google Colab pour le preprocessing
- **Stockage** : Azure Blob Storage pour les modèles
- **API** : Azure Functions (serverless)
- **Algorithmes** : 3 approches (content, collaborative, hybrid)

---

## 🎯 **Slide 4 : Données et modèles**

### **Volume de données**
- **👥 Utilisateurs** : 322,897
- **📰 Articles** : 46,033
- **🔗 Interactions** : Matrice sparse user-item
- **🧠 Embeddings** : 250 dimensions par article

### **Modèles générés**
- **`user_item_matrix.npz`** : Matrice sparse 322,897 × 46,033
- **`user_similarity_topk.parquet`** : 16,144,850 paires de similarité
- **`articles_embeddings.pickle`** : 364,047 × 250 vecteurs
- **`id_mappings.json`** : Correspondances ID utilisateurs/articles

### **Métriques clés**
- **Sparsité** : 99.8% de zéros dans la matrice
- **Engagement** : Poids basés sur le temps de lecture
- **Top-K** : 50 voisins les plus similaires par utilisateur

---

## 🎯 **Slide 5 : Algorithmes implémentés**

### **1. Content-Based Filtering**
- **Principe** : Recommande des articles similaires à ceux déjà lus
- **Technique** : Similarité cosinus sur les embeddings
- **Avantage** : Fonctionne pour nouveaux utilisateurs
- **Fallback** : Popularité globale si aucun historique

### **2. Collaborative Filtering**
- **Principe** : "Les utilisateurs similaires aiment des articles similaires"
- **Technique** : SVD + similarité cosinus (64 composants)
- **Avantage** : Découvre des préférences cachées
- **Performance** : Top-K voisins pré-calculés

### **3. Hybrid (Adaptatif)**
- **Principe** : Combine les deux approches avec poids adaptatifs
- **Technique** : Fonction sigmoïde basée sur l'activité utilisateur
- **Avantage** : Meilleur des deux mondes
- **Adaptation** : Poids automatiques selon le profil utilisateur

---

## 🎯 **Slide 6 : Content-Based Filtering - Détails**

### **Algorithme**
```python
# 1. Récupérer les articles lus par l'utilisateur
clicked_articles = get_user_history(user_id)

# 2. Calculer la similarité cosinus
if len(clicked_articles) > 0:
    similarities = cosine_similarity(clicked_embeddings, all_embeddings)
    recommendations = top_n_articles(similarities)
else:
    # Fallback : articles populaires
    recommendations = get_popular_articles()
```

### **Caractéristiques**
- **Embeddings** : 250 dimensions par article
- **Similarité** : Cosinus entre vecteurs
- **Fallback** : Top articles populaires (score = 0.5)
- **Exclusion** : Articles déjà lus

### **Avantages**
- ✅ Pas de problème de cold start
- ✅ Recommandations explicables
- ✅ Rapide (50-100ms)

---

## 🎯 **Slide 7 : Collaborative Filtering - Détails**

### **Pipeline de construction**
```python
# 1. SVD pour réduction dimensionnelle
svd = TruncatedSVD(n_components=64)
user_embeddings = svd.fit_transform(user_item_matrix)

# 2. Similarité cosinus dans l'espace réduit
similarities = cosine_similarity(user_embeddings)

# 3. Top-K voisins par utilisateur
neighbors = get_top_k_neighbors(similarities, k=50)
```

### **Optimisations**
- **SVD** : 64 composants (variance expliquée ~85%)
- **Pré-calcul** : 16M paires de similarité stockées
- **Cache** : Voisins en mémoire pour O(1) lookup
- **Batch processing** : Traitement par lots de 10,000 utilisateurs

### **Performance**
- **Construction** : ~2 heures sur Google Colab
- **Recommandation** : 100-200ms
- **Mémoire** : Cache optimisé pour Azure Functions

---

## 🎯 **Slide 8 : Approche Hybride Adaptative**

### **Poids adaptatifs**
```python
def get_adaptive_weights(user_id, user_item_matrix):
    # Calcul de l'activité utilisateur (norme L2)
    user_norm = np.linalg.norm(user_vector)
    
    # Fonction sigmoïde pour transition douce
    beta = 1.0 / (1.0 + exp(-steepness * (normalized_activity - mid_point)))
    alpha = 1.0 - beta  # Poids pour content-based
    
    return alpha, beta
```

### **Paramètres**
- **mid_point = 0.15** : Seuil d'activité pour 50/50
- **steepness = 1.5** : Rapidité de transition
- **Rank blending** : Combinaison des classements

### **Logique adaptative**
- **Utilisateur inactif** → Plus de content-based (α=0.8, β=0.2)
- **Utilisateur actif** → Plus de collaborative (α=0.2, β=0.8)
- **Transition douce** → Équilibre automatique

---

## 🎯 **Slide 9 : Déploiement Azure**

### **Architecture cloud**
```
[GitHub] → [Azure Functions] → [Azure Blob Storage]
    ↓              ↓                    ↓
[CI/CD]    [API REST]            [Modèles ML]
```

### **Composants Azure**
- **Azure Functions** : Runtime Python 3.11, serverless
- **Azure Blob Storage** : Stockage des modèles et données
- **Application Insights** : Monitoring et logs
- **Resource Group** : Gestion centralisée

### **Configuration**
- **Runtime** : Python 3.11
- **Mémoire** : 1.5 GB par instance
- **Timeout** : 5 minutes
- **CORS** : Activé pour tous les domaines

---

## 🎯 **Slide 10 : API et Endpoints**

### **Endpoints principaux**

#### **1. Recommandations individuelles**
```bash
GET /api/recommendations?user_id=123&algo=hybrid&top_n=5
```
**Réponse :**
```json
{
  "user_id": 123,
  "algo": "hybrid",
  "recommendations": [
    {
      "article_id": 235689,
      "category_id": 375,
      "words_count": 241,
      "hybrid_score": 0.5594
    }
  ],
  "weights": {"alpha": 0.441, "beta": 0.559}
}
```

#### **2. Toutes les recommandations**
```bash
GET /api/all-recommendations?user_id=123&top_n=5
```
**Retourne** : content, collaborative, hybrid en une seule requête

#### **3. Endpoints de diagnostic**
- `/api/test` : Test de santé
- `/api/diagnostic` : Diagnostic complet
- `/api/test-blob` : Test connectivité blob storage

---

## 🎯 **Slide 11 : Performance et métriques**

### **Temps de réponse (Production)**
- **Content-based** : 50-100ms
- **Collaborative** : 100-200ms  
- **Hybrid** : 150-300ms
- **All recommendations** : 300-500ms
- **Cold start** : 2-5 secondes (première requête)

### **Optimisations implémentées**
- **Cache en mémoire** : Modèles chargés une seule fois
- **Matrices sparse** : Économie mémoire (99.8% de zéros)
- **Pré-calcul** : Similarités utilisateurs pré-calculées
- **Batch processing** : Traitement par lots optimisé

### **Métriques de qualité**
- **Coverage** : 100% des utilisateurs ont des recommandations
- **Diversité** : Articles de différentes catégories
- **Pertinence** : Scores de similarité élevés

---

## 🎯 **Slide 12 : Pipeline de données (Google Colab)**

### **Traitement des données de clics**
```python
# 1. Chargement des fichiers de clics
clicks_data = load_clicks_data_colab(clicks_dir, file_list)

# 2. Calcul des poids d'engagement
data["dwell"] = next_timestamp - current_timestamp
data["engagement"] = dwell / max_dwell_per_user

# 3. Construction de la matrice user-item
user_item_matrix = build_sparse_matrix(interactions)
```

### **Paramètres de traitement**
- **SESSION_IDLE_CAP** : 30 minutes (temps max de lecture)
- **EPSILON** : 0.001 (poids minimum)
- **SVD_COMPONENTS** : 64 (réduction dimensionnelle)
- **TOP_K** : 50 (voisins par utilisateur)

### **Sorties générées**
- Matrice user-item sparse (NPZ)
- Similarités utilisateurs (Parquet)
- Mappings ID (JSON)
- Embeddings articles (Pickle)

---

## 🎯 **Slide 13 : Gestion des nouveaux utilisateurs**

### **Problème du Cold Start**
- **Définition** : Utilisateurs sans historique de clics
- **Impact** : Impossible de calculer des similarités
- **Solution** : Fallback vers popularité globale

### **Algorithme de fallback**
```python
if len(clicked_articles) == 0:
    # Calculer la popularité globale
    popularity = user_item_matrix.sum(axis=0)
    popular_articles = popularity.nlargest(top_n * 3)
    
    # Retourner les plus populaires
    recommendations = popular_articles.head(top_n)
    recommendations["cosine_score"] = 0.5  # Score fixe
```

### **Avantages**
- ✅ **Couverture** : 100% des utilisateurs ont des recommandations
- ✅ **Qualité** : Articles populaires = contenu de qualité
- ✅ **Simplicité** : Pas de complexité algorithmique
- ✅ **Performance** : Calcul rapide et efficace

---

## 🎯 **Slide 14 : Sécurité et configuration**

### **Gestion des secrets**
- **Azure Key Vault** : Stockage sécurisé des clés
- **Variables d'environnement** : Configuration runtime
- **Connection strings** : Chiffrées et sécurisées
- **Git ignore** : Exclusion des fichiers sensibles

### **Configuration Azure**
```json
{
  "AZURE_STORAGE_CONNECTION_STRING": "***",
  "DATA_BASE_DIR": "https://storage.blob.core.windows.net/data",
  "MODEL_DIR": "https://storage.blob.core.windows.net/data/models"
}
```

### **Sécurité réseau**
- **HTTPS** : Toutes les communications chiffrées
- **CORS** : Contrôle d'accès configuré
- **Authentication** : Niveau ANONYMOUS pour démo
- **Rate limiting** : Protection contre les abus

---

## 🎯 **Slide 15 : Monitoring et diagnostic**

### **Application Insights**
- **Métriques** : Temps de réponse, taux d'erreur
- **Logs** : Traces détaillées des requêtes
- **Alertes** : Notifications en cas de problème
- **Dashboard** : Vue d'ensemble en temps réel

### **Endpoints de diagnostic**
```bash
# Test de santé général
curl /api/test

# Diagnostic complet
curl /api/diagnostic
# Retourne : statut modèles, variables env, métriques

# Test blob storage
curl /api/test-blob
# Vérifie la connectivité et liste les fichiers
```

### **Métriques surveillées**
- **Disponibilité** : Uptime de l'API
- **Performance** : Latence des recommandations
- **Erreurs** : Taux d'échec des requêtes
- **Ressources** : Utilisation mémoire/CPU

---

## 🎯 **Slide 16 : Résultats et exemples**

### **Exemple de réponse API**
```json
{
  "user_id": 12345,
  "algo": "hybrid",
  "recommendations": [
    {
      "article_id": 235689,
      "category_id": 375,
      "words_count": 241,
      "hybrid_score": 0.5594
    },
    {
      "article_id": 162235,
      "category_id": 281,
      "words_count": 222,
      "hybrid_score": 0.5270
    }
  ],
  "weights": {
    "alpha": 0.441,
    "beta": 0.559
  }
}
```

### **Comparaison des algorithmes**
| Algorithme | Temps (ms) | Diversité | Personnalisation |
|------------|------------|-----------|------------------|
| Content    | 50-100     | Moyenne   | Faible           |
| Collaborative | 100-200  | Élevée    | Élevée           |
| Hybrid     | 150-300    | Élevée    | Optimale         |

### **Métriques de succès**
- **Taux de réponse** : 100% des requêtes traitées
- **Temps moyen** : < 300ms
- **Satisfaction** : Scores de similarité > 0.5

---

## 🎯 **Slide 17 : Défis techniques résolus**

### **1. Gestion mémoire**
- **Problème** : Matrices de 322K × 46K utilisateurs/articles
- **Solution** : Matrices sparse (99.8% de zéros)
- **Résultat** : Réduction mémoire de 99%

### **2. Optimisation des requêtes**
- **Problème** : Calcul de similarités en temps réel
- **Solution** : Pré-calcul et cache en mémoire
- **Résultat** : Lookup O(1) pour les voisins

### **3. Intégration Azure Blob Storage**
- **Problème** : Chargement de gros modèles
- **Solution** : Téléchargement temporaire et cache
- **Résultat** : Modèles disponibles en < 5 secondes

### **4. Scalabilité**
- **Problème** : Traitement de 16M paires de similarité
- **Solution** : Batch processing et SVD
- **Résultat** : Construction en 2 heures sur Colab

---

## 🎯 **Slide 18 : Améliorations futures**

### **Court terme**
- **Mise à jour temps réel** : Recalcul des modèles périodique
- **A/B Testing** : Comparaison des algorithmes
- **Cache Redis** : Optimisation des performances
- **Monitoring avancé** : Métriques de qualité

### **Moyen terme**
- **Deep Learning** : Intégration de réseaux de neurones
- **Contextual** : Recommandations basées sur l'heure/contexte
- **Multi-modal** : Intégration images et texte
- **Feedback loop** : Apprentissage des clics utilisateurs

### **Long terme**
- **Temps réel** : Mise à jour continue des modèles
- **Fédéré** : Apprentissage distribué
- **Explicabilité** : Explication des recommandations
- **Personnalisation** : Adaptation fine par utilisateur

---

## 🎯 **Slide 19 : Conclusion**

### **Réalisations**
- ✅ **Système fonctionnel** : Déployé en production sur Azure
- ✅ **Approche hybride** : Combine content + collaborative efficacement
- ✅ **Scalabilité** : Gère 322K utilisateurs et 46K articles
- ✅ **Performance** : Temps de réponse < 300ms
- ✅ **Robustesse** : Gestion des nouveaux utilisateurs

### **Points forts**
- **Architecture cloud** : Serverless et scalable
- **Algorithmes avancés** : SVD, embeddings, hybrid adaptatif
- **Optimisations** : Cache, matrices sparse, pré-calcul
- **Monitoring** : Diagnostic et métriques complètes

### **Impact**
- **Expérience utilisateur** : Recommandations pertinentes
- **Engagement** : Articles diversifiés et personnalisés
- **Technique** : Architecture moderne et maintenable

---

## 🎯 **Slide 20 : Questions**

### **Temps d'échange**
- **Questions techniques** : Algorithmes, architecture, déploiement
- **Démonstration** : Test en direct de l'API
- **Code** : Examen du code source
- **Métriques** : Analyse des performances

### **Ressources**
- **Repository** : [Lien GitHub]
- **API** : https://collaborative-filtering-flex-v3.azurewebsites.net
- **Documentation** : README.md complet
- **Contact** : [Votre email]

### **Prochaines étapes**
- **Feedback** : Améliorations suggérées
- **Collaboration** : Intégration avec d'autres systèmes
- **Évolution** : Roadmap technique

---

## 📋 **Notes pour la présentation**

### **Durée recommandée**
- **Présentation** : 15-20 minutes
- **Questions** : 5-10 minutes
- **Total** : 20-30 minutes

### **Points clés à souligner**
1. **Innovation** : Approche hybride adaptative
2. **Performance** : Optimisations techniques avancées
3. **Production** : Déploiement réel sur Azure
4. **Scalabilité** : Gestion de gros volumes de données

### **Démonstrations possibles**
- Test de l'API en direct
- Comparaison des algorithmes
- Visualisation des métriques
- Code source des algorithmes

### **Questions fréquentes**
- **Coût** : Azure Functions serverless (pay-per-use)
- **Maintenance** : Mise à jour des modèles périodique
- **Précision** : Métriques de qualité des recommandations
- **Évolutivité** : Ajout de nouveaux utilisateurs/articles
