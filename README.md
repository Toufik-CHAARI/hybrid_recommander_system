# Collaborative Filtering Recommendation System

A comprehensive recommendation system that combines content-based, collaborative filtering, and hybrid approaches for news article recommendations. **Now fully deployed on Azure Functions with blob storage integration!**

## 🎯 Overview

This system provides personalized article recommendations using three different algorithms:
- **Content-based**: Uses article embeddings and user reading history
- **Collaborative**: Uses user-item interactions and user similarity
- **Hybrid**: Adaptively combines both approaches based on user activity

## 🏗️ Architecture

### Core Components

- **`function_app.py`**: Main Azure Function with REST API endpoints (moved to root)
- **`recommender/`**: Recommendation algorithm implementations
  - `recommend_content_v2.py`: Content-based recommendations with blob storage support
  - `recommend_collab.py`: Collaborative filtering recommendations with blob storage support
  - `recommend_hybrid_v2.py`: Hybrid recommendations with adaptive weights and blob storage support
  - `model_updater.py`: Model loading utilities
- **`data/`**: Model files and metadata (stored in Azure Blob Storage)
  - `models/`: Collaborative filtering models
  - `articles_metadata.csv`: Article information
  - `articles_embeddings.pickle`: Article embeddings

### Model Files

The system uses pre-built models created in Google Colab and stored in Azure Blob Storage:

- **`user_item_matrix.npz`**: Sparse matrix of user-article interactions with engagement weights
- **`user_similarity_topk.parquet`**: Precomputed user similarity pairs
- **`id_mappings.json`**: User and article ID mappings
- **`articles_embeddings.pickle`**: Article content embeddings

## 🚀 API Endpoints

### Production URL
```
https://collaborative-filtering-flex-v3.azurewebsites.net/api/
```

### 1. Individual Recommendations

**Endpoint**: `GET /api/recommendations`

**Parameters**:
- `user_id` (required): User ID to get recommendations for
- `algo` (optional): Algorithm type (`hybrid`, `collaborative`, `content`) - defaults to `hybrid`
- `top_n` (optional): Number of recommendations (default: 5)

**Examples**:
```bash
# Hybrid recommendations (default)
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/recommendations?user_id=123&top_n=5"

# Content-based recommendations
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/recommendations?user_id=123&algo=content&top_n=3"

# Collaborative recommendations
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/recommendations?user_id=123&algo=collaborative&top_n=5"
```

**Response Format**:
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
  "weights": {
    "alpha": 0.441,
    "beta": 0.559
  }
}
```

### 2. All Recommendations

**Endpoint**: `GET /api/all-recommendations`

**Parameters**:
- `user_id` (required): User ID to get recommendations for
- `top_n` (optional): Number of recommendations per type (default: 5)

**Example**:
```bash
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/all-recommendations?user_id=123&top_n=5"
```

**Response Format**:
```json
{
  "user_id": 123,
  "recommendations": {
    "content": [
      {
        "article_id": 162235,
        "category_id": 281,
        "words_count": 222,
        "cosine_score": 0.5270
      }
    ],
    "collaborative": [
      {
        "article_id": 235689,
        "category_id": 375,
        "words_count": 241,
        "weighted_score": 2.3845
      }
    ],
    "hybrid": [
      {
        "article_id": 235689,
        "category_id": 375,
        "words_count": 241,
        "hybrid_score": 0.5594
      }
    ]
  },
  "weights": {
    "alpha": 0.441,
    "beta": 0.559
  }
}
```

### 3. Test and Diagnostic Endpoints

**`/api/test`** - Basic application health check
```bash
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/test"
```

**`/api/diagnostic`** - Comprehensive system diagnostics
```bash
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/diagnostic"
```

**`/api/test-embeddings`** - Test embeddings loading from blob storage
```bash
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/test-embeddings"
```

**`/api/test-file-loading`** - Test file loading without models
```bash
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/test-file-loading"
```

**`/api/test-blob`** - Test blob storage connectivity
```bash
curl "https://collaborative-filtering-flex-v3.azurewebsites.net/api/test-blob"
```

## 🧠 Recommendation Algorithms

### Content-Based Recommendations

- Uses article embeddings (250-dimensional vectors)
- Computes cosine similarity between user's read articles and all articles
- Falls back to popularity-based recommendations for new users
- Returns articles with highest similarity scores
- **✅ Now supports Azure Blob Storage**

### Collaborative Filtering

- Uses precomputed user similarity matrix (SVD-based, 64 components)
- Finds similar users and recommends articles they liked
- Uses engagement-weighted user-item matrix
- Excludes articles already read by the user
- **✅ Now supports Azure Blob Storage**

### Hybrid Recommendations

- **Adaptive Weighting**: Automatically balances content vs collaborative based on user activity
- **Activity Metric**: L2 norm of user's engagement vector
- **Sigmoid Function**: Smooth transition between algorithms
- **Parameters**:
  - `mid_point = 0.15`: Activity threshold for 50/50 split
  - `steepness = 1.5`: Transition sharpness
- **Rank Blending**: Combines recommendation rankings from both algorithms
- **✅ Now supports Azure Blob Storage**

## 📊 User Activity Assessment

The system uses **L2 norm** of user engagement vectors to assess activity:

```python
user_norm = sqrt(sum(engagement_weight² for all articles))
```

**Engagement weights** represent:
- Dwell time on articles (capped at 30 minutes)
- Per-user normalized (user's max dwell time = 1.0)
- Averaged across multiple clicks on same article
- Minimum floor value of 0.001

**Activity levels**:
- **Low activity**: More content-based recommendations
- **High activity**: More collaborative recommendations
- **Balanced**: Smooth transition based on sigmoid function

## 🛠️ Setup and Installation

### Prerequisites

- Python 3.11+
- Azure Functions Core Tools
- Azure CLI
- Required packages (see `requirements.txt`)

### Local Development

1. **Clone and setup**:
   ```bash
   git clone <repository>
   cd collaborative-filtering
   python -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure local settings**:
   ```bash
   # Update local.settings.json with your Azure Storage connection string
   cp azure_app_settings_prod.json local.settings.json
   # Edit local.settings.json with your actual connection string
   ```

3. **Start Azure Function locally**:
   ```bash
   func start
   ```

4. **Test endpoints**:
   ```bash
   curl "http://localhost:7071/api/recommendations?user_id=1&algo=hybrid&top_n=5"
   ```

### Model Building (Google Colab)

The `colab_process_all_data.py` script processes click data and builds:

1. **User-Item Matrix**: Engagement-weighted interactions
2. **User Similarity**: SVD-based similarity computation
3. **ID Mappings**: User and article ID translations

**Key parameters**:
- `TOP_K = 50`: Number of similar users per user
- `SVD_COMPONENTS = 64`: Dimensionality reduction
- `SESSION_IDLE_CAP = 30 * 60 * 1000`: Maximum dwell time (30 minutes)

## 📁 Project Structure

```
collaborative-filtering/
├── function_app.py              # Main Azure Function (moved to root)
├── host.json                    # Function configuration
├── requirements.txt             # Function dependencies
├── local.settings.json          # Local settings
├── azure_app_settings.json      # Azure app settings (templates)
├── azure_app_settings_prod.json # Production settings (sensitive)
├── azure_config.json            # Azure deployment configuration
├── recommender/
│   ├── recommend_content_v2.py  # Content-based algorithm
│   ├── recommend_collab.py      # Collaborative algorithm
│   ├── recommend_hybrid_v2.py   # Hybrid algorithm
│   └── model_updater.py         # Model loading utilities
├── data/
│   ├── models/                  # Generated model files
│   │   ├── user_item_matrix.npz
│   │   ├── user_similarity_topk.parquet
│   │   └── id_mappings.json
│   ├── articles_metadata.csv    # Article information
│   └── articles_embeddings.pickle # Article embeddings
├── perso/                       # Personal documentation
│   ├── AZURE_DEPLOYMENT_GUIDE.md
│   ├── AZURE_PORTAL_DEPLOYMENT.md
│   ├── COLAB_INSTRUCTIONS.md
│   └── DEPLOYMENT_CHECKLIST.md
├── main.py                      # Alternative entry point
└── README.md                    # This file
```

## 🔧 Configuration

### Azure Blob Storage Integration

The system now uses Azure Blob Storage for model files:

```json
{
  "FUNCTIONS_WORKER_RUNTIME": "python",
  "FUNCTIONS_EXTENSION_VERSION": "~4",
  "DATA_BASE_DIR": "https://collaborativefiltera229.blob.core.windows.net/data",
  "MODEL_DIR": "https://collaborativefiltera229.blob.core.windows.net/data/models",
  "AZURE_STORAGE_CONNECTION_STRING": "YOUR_CONNECTION_STRING_HERE",
  "WEBSITE_RUN_FROM_PACKAGE": "1",
  "PYTHON_VERSION": "3.11"
}
```

### Adaptive Weight Parameters

The hybrid algorithm uses configurable parameters in `recommend_hybrid_v2.py`:

```python
def get_adaptive_weights_sigmoid(
    user_id: int,
    user_item_matrix,
    mid_point: float = 0.15,    # Activity threshold
    steepness: float = 1.5,     # Transition sharpness
    model_dir: str = "models",
):
```

**Tuning guidelines**:
- **Higher mid_point**: More users get content-based recommendations
- **Lower mid_point**: More users get collaborative recommendations  
- **Higher steepness**: Sharper transition between algorithms
- **Lower steepness**: Gradual transition between algorithms

## 🚀 Deployment

### Azure Deployment (Current Status: ✅ DEPLOYED)

**Production URL**: `https://collaborative-filtering-flex-v3.azurewebsites.net`

**Deployment Steps**:
1. **Manual deployment** (current method):
   ```bash
   func azure functionapp publish collaborative-filtering-flex-v3 --python
   ```

2. **Configure app settings** in Azure portal:
   - `DATA_BASE_DIR`: `https://collaborativefiltera229.blob.core.windows.net/data`
   - `MODEL_DIR`: `https://collaborativefiltera229.blob.core.windows.net/data/models`
   - `AZURE_STORAGE_CONNECTION_STRING`: Your storage connection string

3. **Model files** are stored in Azure Blob Storage:
   - Container: `data`
   - Path: `models/` for model files, root for metadata

### GitHub Actions (To be fixed)

The GitHub Actions workflow needs to be updated for the new project structure:

```yaml
# .github/workflows/master_collaborative-filtering-rg-v2.yml
AZURE_FUNCTIONAPP_PACKAGE_PATH: '.'  # Changed from 'azure_function'
```

## 📈 Performance

### Model Statistics

- **Users**: 322,897
- **Articles**: 46,033  
- **User-Item Matrix**: 322,897 × 46,033 (sparse)
- **User Similarities**: 16,144,850 pairs
- **Article Embeddings**: 364,047 × 250

### Response Times (Production)

- **Content-based**: ~50-100ms
- **Collaborative**: ~100-200ms
- **Hybrid**: ~150-300ms
- **All recommendations**: ~300-500ms
- **Cold start**: ~2-5 seconds (first request after idle)

### Blob Storage Performance

- **File downloads**: Cached in memory after first load
- **Temporary files**: Automatically cleaned up
- **Connection pooling**: Optimized for Azure Functions

## 🐛 Troubleshooting

### Common Issues

1. **"Models not loaded" error**:
   - ✅ **Fixed**: Models now load from Azure Blob Storage
   - Check Azure Storage connection string
   - Verify blob storage permissions

2. **Empty recommendations**:
   - Verify user_id exists in the system
   - Check if user has any interaction history

3. **Import errors**:
   - ✅ **Fixed**: All dependencies properly installed
   - Check Python path configuration

4. **Blob storage access errors**:
   - ✅ **Fixed**: All modules now use Azure Storage SDK
   - Verify connection string is correct
   - Check storage account permissions

### Debug Mode

Enable debug output by setting environment variable:
```bash
export DEBUG=1
```

### Production Monitoring

- **Application Insights**: Enabled
- **Log streaming**: Available in Azure portal
- **Health checks**: `/api/test` and `/api/diagnostic` endpoints

## 🔒 Security

### Secrets Management

- **Production secrets**: Stored in `azure_app_settings_prod.json` (not versioned)
- **Connection strings**: Managed through Azure portal
- **Blob storage**: Private access with connection string authentication

### File Security

- **Sensitive files**: Excluded from git via `.gitignore`
- **Environment variables**: Used for all sensitive configuration
- **Blob storage**: Secure access with Azure Storage SDK

## 📝 License

This project is part of an educational collaborative filtering implementation.



---

**Last updated**: October 15, 2025  
**Status**: ✅ Production Ready  
**URL**: https://collaborative-filtering-flex-v3.azurewebsites.net