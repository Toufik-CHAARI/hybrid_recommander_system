# azure_function/function_app.py
import azure.functions as func
import json
import os
import sys
import pickle
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
import traceback
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

def safe_json_serialize(obj):
    """Safely serialize objects to JSON, handling numpy and pandas types"""
    try:
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        elif hasattr(obj, 'to_dict'):
            return obj.to_dict()
        else:
            return str(obj)
    except Exception as e:
        return str(obj)

def safe_json_dumps(data):
    """Safely convert data to JSON string"""
    try:
        return json.dumps(data, ensure_ascii=False, default=safe_json_serialize)
    except Exception as e:
        return json.dumps({"error": f"Serialization error: {str(e)}"}, ensure_ascii=False)

try:
    import sys
    import os
    # Add the current directory to Python path for local testing
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    from scipy.sparse import load_npz, csr_matrix
    from recommender.recommend_content_v2 import recommend_content_based
    from recommender.recommend_collab import recommend_collaborative
    from recommender.recommend_hybrid_v2 import recommend_hybrid
    IMPORTS_LOADED = True
    print("✅ All imports loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    IMPORTS_LOADED = False

# -----------------------------------------------------
# 🧩 PATH CONFIGURATION
# -----------------------------------------------------
# You can override via Azure App Settings:
#   DATA_BASE_DIR, MODEL_DIR
BASE_DIR = os.environ.get(
    "DATA_BASE_DIR",
    os.path.join(os.path.dirname(__file__), 'data')
)
MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    os.path.join(BASE_DIR, 'models')
)

# Check if we're using Azure Storage URLs
def get_file_path(base_path, filename):
    """Get file path, handling both local paths and Azure Storage URLs"""
    if base_path.startswith('http'):
        # Azure Storage URL
        return f"{base_path.rstrip('/')}/{filename}"
    else:
        # Local path
        return os.path.join(base_path, filename)

def download_from_blob_storage(url, local_path):
    """Download file from Azure Blob Storage to local path"""
    try:
        from azure.storage.blob import BlobServiceClient
        from azure.core.exceptions import AzureError
        
        print(f"🔍 Attempting to download: {url}")
        
        # Get storage connection string from environment
        connection_string = os.environ.get('AZURE_STORAGE_CONNECTION_STRING')
        if not connection_string:
            print("❌ AZURE_STORAGE_CONNECTION_STRING not found in environment")
            return False
        
        print(f"✅ Connection string found, parsing URL...")
        
        # Parse URL to get container and blob name
        if 'blob.core.windows.net/' in url:
            parts = url.split('blob.core.windows.net/')
            if len(parts) == 2:
                container_and_blob = parts[1]
                container, blob_name = container_and_blob.split('/', 1)
                
                print(f"📦 Container: {container}, Blob: {blob_name}")
                
                # Create blob service client using connection string
                blob_service_client = BlobServiceClient.from_connection_string(connection_string)
                blob_client = blob_service_client.get_blob_client(container=container, blob=blob_name)
                
                # Check if blob exists
                if not blob_client.exists():
                    print(f"❌ Blob does not exist: {blob_name}")
                    return False
                
                # Download blob to local file
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                
                print(f"📥 Downloading to: {local_path}")
                with open(local_path, "wb") as download_file:
                    download_file.write(blob_client.download_blob().readall())
                
                print(f"✅ Downloaded {blob_name} from {container}")
                return True
            else:
                print(f"❌ Invalid URL format: {url}")
                return False
        else:
            print(f"❌ Not a blob storage URL: {url}")
            return False
        
    except Exception as e:
        print(f"❌ Failed to download {url}: {e}")
        import traceback
        print(f"❌ Traceback: {traceback.format_exc()}")
        return False

def load_file_from_blob_or_local(blob_url, local_path, loader_func):
    """Load file from blob storage or local path"""
    print(f"🔍 Loading file: {blob_url} -> {local_path}")
    
    if blob_url.startswith('http'):
        # Try to download from blob storage first
        temp_path = f"/tmp/{os.path.basename(local_path)}"
        print(f"📥 Attempting to download from blob storage to: {temp_path}")
        
        if download_from_blob_storage(blob_url, temp_path):
            print(f"✅ Download successful, loading with {loader_func.__name__}")
            try:
                return loader_func(temp_path)
            finally:
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    print(f"🗑️ Cleaned up temp file: {temp_path}")
        else:
            print(f"❌ Download failed, trying local path: {local_path}")
            # Fallback to local path if it exists
            if os.path.exists(local_path):
                print(f"✅ Local file found, loading with {loader_func.__name__}")
                return loader_func(local_path)
            else:
                print(f"❌ Local file not found: {local_path}")
                raise FileNotFoundError(f"File not found: {blob_url} or {local_path}")
    else:
        # Local path
        print(f"📁 Loading local file: {local_path}")
        if os.path.exists(local_path):
            return loader_func(local_path)
        else:
            raise FileNotFoundError(f"File not found: {local_path}")

ARTICLES_PARQUET = get_file_path(MODEL_DIR, "articles.parquet")
EMBED_NPY        = get_file_path(MODEL_DIR, "article_embeddings.npy")
ARTICLES_CSV     = get_file_path(BASE_DIR, "articles_metadata.csv")
EMBED_PKL        = get_file_path(BASE_DIR, "articles_embeddings.pickle")

UI_NPZ           = get_file_path(MODEL_DIR, "user_item_matrix.npz")
SIM_TOPK_PARQUET = get_file_path(MODEL_DIR, "user_similarity_topk.parquet")
MAPPINGS_JSON    = get_file_path(MODEL_DIR, "id_mappings.json")

# -----------------------------------------------------
# ⚡ LOAD MODELS (only once per cold start)
# -----------------------------------------------------
print("🚀 Loading recommender artifacts...")

articles_df: pd.DataFrame = pd.DataFrame()
article_embeddings: Optional[np.ndarray] = None
user_item_matrix: Optional[csr_matrix] = None
user_similarity_df: Optional[pd.DataFrame] = None

# NEW: compact neighbor cache → O(1) per request
_USER_NEIGHBORS: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

def _load_articles_and_embeddings() -> tuple[pd.DataFrame, Optional[np.ndarray]]:
    """
    Load article metadata + embeddings with graceful fallbacks:
      1) Prefer models/articles.parquet + models/article_embeddings.npy
      2) Else data/articles_metadata.csv + data/articles_embeddings.pickle
         - pickle may be dict {article_id: vector} or ndarray
         - if dict, we align rows to articles_df order and build np.ndarray
    """
    # --- Articles metadata
    try:
        # Try parquet first if pyarrow is available
        try:
            df = load_file_from_blob_or_local(ARTICLES_PARQUET, "data/articles.parquet", pd.read_parquet)
        except:
            # Fallback to CSV
            df = load_file_from_blob_or_local(ARTICLES_CSV, "data/articles_metadata.csv", pd.read_csv)
    except:
        raise FileNotFoundError("No articles metadata found (articles.parquet or articles_metadata.csv).")

    need_cols = {"article_id", "category_id", "words_count"}
    missing = need_cols - set(df.columns)
    if missing:
        raise ValueError(f"Articles metadata missing columns: {missing}")

    df["article_id"] = df["article_id"].astype(int)
    df["category_id"] = df["category_id"].astype(int)
    df["words_count"] = df["words_count"].astype(int)

    # --- Embeddings
    try:
        E = load_file_from_blob_or_local(EMBED_NPY, "data/article_embeddings.npy", np.load)
        E = E.astype(np.float32)
        if E.shape[0] != len(df):
            print(f"⚠️ Embeddings rows ({E.shape[0]}) != articles rows ({len(df)}).")
        return df, E
    except:
        # Fallback: pickle
        try:
            def load_pickle(path):
                with open(path, "rb") as f:
                    return pickle.load(f)
            emb_obj = load_file_from_blob_or_local(EMBED_PKL, "data/articles_embeddings.pickle", load_pickle)
        except:
            raise FileNotFoundError("articles_embeddings.pickle not found or cannot be read.")

        if isinstance(emb_obj, dict):
            # dict {article_id: vector}
            id_list = df["article_id"].astype(int).tolist()
            first_vec = next(iter(emb_obj.values()))
            dim = len(first_vec)
            E = np.zeros((len(id_list), dim), dtype=np.float32)
            miss = 0
            for i, aid in enumerate(id_list):
                vec = emb_obj.get(int(aid))
                if vec is None:
                    miss += 1
                else:
                    E[i] = np.asarray(vec, dtype=np.float32)
            if miss:
                print(f"⚠️ {miss} article_ids missing in embeddings pickle; filled with zeros.")
            return df, E

        # ndarray
        E = np.asarray(emb_obj, dtype=np.float32)
        if E.shape[0] != len(df):
            raise ValueError(
                f"Embeddings ndarray rows ({E.shape[0]}) != articles rows ({len(df)}). "
                "Provide dict pickle or use the Colab step to write article_embeddings.npy aligned to articles.parquet."
            )
        return df, E

    print("ℹ️ No embeddings found — content-based will return empty for users without clicks.")
    return df, None

def _load_user_artifacts():
    # user-item matrix
    def load_npz_file(path):
        return load_npz(path).astype(np.float32)
    
    X = load_file_from_blob_or_local(UI_NPZ, "data/models/user_item_matrix.npz", load_npz_file)

    # similarity top-k parquet (external IDs expected)
    try:
        df_sim = load_file_from_blob_or_local(SIM_TOPK_PARQUET, "data/models/user_similarity_topk.parquet", pd.read_parquet)
    except:
        # If parquet fails, we need to handle this differently
        raise FileNotFoundError("user_similarity_topk.parquet not found or cannot be read. Parquet support may be missing.")
    # light dtypes
    df_sim["user_id"] = df_sim["user_id"].astype(np.int64)
    df_sim["neighbor_id"] = df_sim["neighbor_id"].astype(np.int64)
    df_sim["similarity"] = df_sim["similarity"].astype(np.float32)

    # mappings presence check (used by recommenders)
    def load_json_file(path):
        import json
        with open(path, 'r') as f:
            return json.load(f)
    
    mappings = load_file_from_blob_or_local(MAPPINGS_JSON, "data/models/id_mappings.json", load_json_file)
    print(f"✅ Loaded mappings with {len(mappings)} entries")

    return X, df_sim

def _build_neighbor_cache(df_sim: pd.DataFrame) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    Convert the large similarity DataFrame into an in-memory dict:
      { user_id: (neighbor_ids[np.int64], similarities[np.float32]) }
    """
    cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    # Sort once so we always have neighbors ordered by similarity desc
    df_sim = df_sim.sort_values(["user_id", "similarity"], ascending=[True, False])
    for uid, g in df_sim.groupby("user_id", sort=False):
        cache[int(uid)] = (
            g["neighbor_id"].to_numpy(dtype=np.int64),
            g["similarity"].to_numpy(dtype=np.float32),
        )
    return cache

def _neighbors_df_for(uid: int) -> pd.DataFrame:
    """
    Build a tiny DataFrame for one user's neighbors
    so we can reuse recommend_collaborative() as-is.
    """
    tup = _USER_NEIGHBORS.get(uid)
    if not tup:
        return pd.DataFrame(columns=["user_id", "neighbor_id", "similarity"])
    n_ids, n_sims = tup
    return pd.DataFrame({
        "user_id": np.repeat(uid, len(n_ids)),
        "neighbor_id": n_ids,
        "similarity": n_sims
    })

try:
    articles_df, article_embeddings = _load_articles_and_embeddings()
    user_item_matrix, user_similarity_df = _load_user_artifacts()

    # Build O(1) neighbor cache and free big DF to save RAM
    _USER_NEIGHBORS = _build_neighbor_cache(user_similarity_df)
    # Free the large DataFrame to reduce memory footprint
    user_similarity_df = None

    # Sanity: user_item_matrix orientation (should be users x items already from Colab)
    # We don't transpose automatically; ensure your Colab outputs are correct.
    print(f"✅ Artifacts loaded. Users×Items = {user_item_matrix.shape[0]}×{user_item_matrix.shape[1]}")
    print(f"✅ Neighbor cache size: {len(_USER_NEIGHBORS):,} users")

except Exception as e:
    print(f"❌ Model loading error: {e}")
    articles_df = pd.DataFrame()
    article_embeddings = None
    user_item_matrix = None
    user_similarity_df = None
    _USER_NEIGHBORS = {}

# -----------------------------------------------------
# ☁️ AZURE FUNCTION APP
# -----------------------------------------------------
app = func.FunctionApp()

@app.route(route="test", auth_level=func.AuthLevel.ANONYMOUS)
def test(req: func.HttpRequest) -> func.HttpResponse:
    """Simple test function to verify deployment works"""
    try:
        return func.HttpResponse(
            safe_json_dumps({
                "message": "Function App is working!", 
                "status": "success",
                "imports_loaded": IMPORTS_LOADED,
                "models_ready": _models_ready() if 'IMPORTS_LOADED' in globals() else False,
                "timestamp": str(datetime.now())
            }),
            mimetype="application/json",
            status_code=200,
        )
    except Exception as e:
        return func.HttpResponse(
            safe_json_dumps({
                "message": "Function App error!", 
                "status": "error",
                "error": str(e),
                "timestamp": str(datetime.now())
            }),
            mimetype="application/json",
            status_code=500,
        )

@app.route(route="test-embeddings", auth_level=func.AuthLevel.ANONYMOUS)
def test_embeddings(req: func.HttpRequest) -> func.HttpResponse:
    """Test function to verify embeddings loading works"""
    try:
        # Test loading embeddings specifically
        test_result = {
            "message": "Testing embeddings loading...",
            "status": "success",
            "timestamp": str(datetime.now())
        }
        
        # Try to load embeddings
        try:
            E = load_file_from_blob_or_local(EMBED_NPY, "data/article_embeddings.npy", np.load)
            test_result["embeddings_npy"] = f"Success: shape {E.shape}"
        except Exception as e:
            test_result["embeddings_npy"] = f"Failed: {str(e)}"
        
        # Try to load pickle fallback
        try:
            def load_pickle(path):
                with open(path, "rb") as f:
                    return pickle.load(f)
            emb_obj = load_file_from_blob_or_local(EMBED_PKL, "data/articles_embeddings.pickle", load_pickle)
            test_result["embeddings_pickle"] = f"Success: type {type(emb_obj)}"
        except Exception as e:
            test_result["embeddings_pickle"] = f"Failed: {str(e)}"
        
        return func.HttpResponse(
            safe_json_dumps(test_result),
            mimetype="application/json",
            status_code=200,
        )
    except Exception as e:
        return func.HttpResponse(
            safe_json_dumps({
                "message": "Embeddings test error!", 
                "status": "error",
                "error": str(e),
                "timestamp": str(datetime.now())
            }),
            mimetype="application/json",
            status_code=500,
        )

@app.route(route="test-file-loading", auth_level=func.AuthLevel.ANONYMOUS)
def test_file_loading(req: func.HttpRequest) -> func.HttpResponse:
    """Test endpoint to verify file loading works without models"""
    try:
        # Test loading a simple file from blob storage
        test_url = "https://collaborativefiltera229.blob.core.windows.net/data/models/id_mappings.json"
        test_local_path = os.path.join(BASE_DIR, "models", "id_mappings.json")
        
        def load_json_file(path):
            import json
            with open(path, 'r') as f:
                return json.load(f)
        
        print(f"🧪 Testing file loading: {test_url}")
        result = load_file_from_blob_or_local(test_url, test_local_path, load_json_file)
        
        return func.HttpResponse(
            safe_json_dumps({
                "message": "File loading test successful!",
                "result_type": str(type(result)),
                "result_keys": list(result.keys()) if isinstance(result, dict) else "Not a dict"
            }),
            mimetype="application/json",
            status_code=200,
        )
        
    except Exception as e:
        return func.HttpResponse(
            safe_json_dumps({
                "error": f"File loading test failed: {str(e)}",
                "traceback": traceback.format_exc()
            }),
            mimetype="application/json",
            status_code=500,
        )

@app.route(route="test-blob", auth_level=func.AuthLevel.ANONYMOUS)
def test_blob(req: func.HttpRequest) -> func.HttpResponse:
    """Test endpoint to verify blob storage connectivity"""
    try:
        from azure.storage.blob import BlobServiceClient
        
        # Get storage connection string from environment
        connection_string = os.environ.get('AZURE_STORAGE_CONNECTION_STRING')
        if not connection_string:
            return func.HttpResponse(
                safe_json_dumps({"error": "AZURE_STORAGE_CONNECTION_STRING not found"}),
                mimetype="application/json",
                status_code=500,
            )
        
        # Test blob storage connectivity
        blob_service_client = BlobServiceClient.from_connection_string(connection_string)
        container_client = blob_service_client.get_container_client("data")
        
        # List blobs to test connectivity
        blobs = list(container_client.list_blobs())
        blob_names = [blob.name for blob in blobs]
        
        return func.HttpResponse(
            safe_json_dumps({
                "message": "Blob storage connectivity successful!",
                "blobs_found": len(blob_names),
                "blob_names": blob_names[:5]  # Show first 5 blobs
            }),
            mimetype="application/json",
            status_code=200,
        )
        
    except Exception as e:
        return func.HttpResponse(
            safe_json_dumps({"error": f"Blob storage test failed: {str(e)}"}),
            mimetype="application/json",
            status_code=500,
        )

def _models_ready() -> bool:
    # valid if matrix + articles are present AND we have either df or cache
    neighbors_ok = (user_similarity_df is not None) or (len(_USER_NEIGHBORS) > 0)
    return (user_item_matrix is not None) and neighbors_ok and (articles_df is not None)

@app.route(route="recommendations", auth_level=func.AuthLevel.ANONYMOUS)
def recommendations(req: func.HttpRequest) -> func.HttpResponse:
    """
    GET /api/recommendations?user_id=123&top_n=5&algo=hybrid|collab|content
    """
    if not IMPORTS_LOADED:
        return func.HttpResponse(
            safe_json_dumps({"error": "Import error - modules not loaded"}),
            mimetype="application/json",
            status_code=500,
        )
    
    if not _models_ready():
        return func.HttpResponse(
            safe_json_dumps({"error": "Models not loaded."}),
            mimetype="application/json",
            status_code=500,
        )

    # Params
    try:
        user_id = int(req.params.get("user_id"))
    except (TypeError, ValueError):
        return func.HttpResponse(
            safe_json_dumps({"error": "Missing or invalid 'user_id' parameter."}),
            mimetype="application/json",
            status_code=400,
        )

    try:
        top_n = int(req.params.get("top_n", 5))
    except (TypeError, ValueError):
        top_n = 5
    algo = (req.params.get("algo") or "hybrid").lower()
    # Map common variations to standard names
    if algo in ("collaborative", "collab"):
        algo = "collab"
    elif algo in ("content", "content-based"):
        algo = "content"
    elif algo in ("hybrid", "hybrid-based"):
        algo = "hybrid"
    else:
        algo = "hybrid"  # default fallback

    print(f"🎯 API request → user_id={user_id}, top_n={top_n}, algo={algo}")

    try:
        if algo == "content":
            recs_content = recommend_content_based(
                user_id=user_id,
                user_item_matrix=user_item_matrix,
                article_embeddings=article_embeddings,
                articles_df=articles_df,
                top_n=top_n,
                model_dir=MODEL_DIR,
            )
            result = {
                "user_id": user_id,
                "algo": "content",
                "recommendations": recs_content.to_dict(orient="records") if recs_content is not None else [],
            }
            return func.HttpResponse(safe_json_dumps(result), mimetype="application/json", status_code=200)

        if algo == "collab":
            # use tiny per-user df to avoid scanning the big table
            user_neighbors_df = _neighbors_df_for(user_id)
            recs_collab = recommend_collaborative(
                user_id=user_id,
                user_item_matrix=user_item_matrix,
                user_similarity_df=user_neighbors_df,
                articles_df=articles_df,
                top_n=top_n,
                model_dir=MODEL_DIR,
            )
            result = {
                "user_id": user_id,
                "algo": "collab",
                "recommendations": recs_collab.to_dict(orient="records") if recs_collab is not None else [],
            }
            return func.HttpResponse(safe_json_dumps(result), mimetype="application/json", status_code=200)

        # hybrid
        user_neighbors_df = _neighbors_df_for(user_id)
        recs_hybrid, alpha, beta = recommend_hybrid(
            user_id=user_id,
            user_item_matrix=user_item_matrix,
            article_embeddings=article_embeddings,
            articles_df=articles_df,
            user_similarity_df=user_neighbors_df,  # pass the tiny df
            top_n=top_n,
            model_dir=MODEL_DIR,
        )
        result = {
            "user_id": user_id,
            "algo": "hybrid",
            "recommendations": recs_hybrid.to_dict(orient="records") if recs_hybrid is not None else [],
            "weights": {"alpha": float(alpha), "beta": float(beta)},
        }
        return func.HttpResponse(safe_json_dumps(result), mimetype="application/json", status_code=200)

    except Exception as e:
        print(f"❌ Error while processing recommendations: {e}")
        print(f"❌ Traceback: {traceback.format_exc()}")
        return func.HttpResponse(
            safe_json_dumps({"error": "Internal server error", "details": str(e)}),
            mimetype="application/json",
            status_code=500,
        )

@app.route(route="all-recommendations", auth_level=func.AuthLevel.ANONYMOUS)
def all_recommendations(req: func.HttpRequest) -> func.HttpResponse:
    """
    GET /api/all-recommendations?user_id=123&top_n=5
    Returns {content, collab, hybrid} in one JSON with weights.
    """
    if not IMPORTS_LOADED:
        return func.HttpResponse(
            safe_json_dumps({"error": "Import error - modules not loaded"}),
            mimetype="application/json",
            status_code=500,
        )
    
    if not _models_ready():
        return func.HttpResponse(
            safe_json_dumps({"error": "Models not loaded."}),
            mimetype="application/json",
            status_code=500,
        )

    # Params
    try:
        user_id = int(req.params.get("user_id"))
    except (TypeError, ValueError):
        return func.HttpResponse(
            safe_json_dumps({"error": "Missing or invalid 'user_id' parameter."}),
            mimetype="application/json",
            status_code=400,
        )

    try:
        top_n = int(req.params.get("top_n", 5))
    except (TypeError, ValueError):
        top_n = 5

    print(f"🎯 All-recommendations API request → user_id={user_id}, top_n={top_n}")

    try:
        user_neighbors_df = _neighbors_df_for(user_id)

        recs_content = recommend_content_based(
            user_id=user_id,
            user_item_matrix=user_item_matrix,
            article_embeddings=article_embeddings,
            articles_df=articles_df,
            top_n=top_n,
            model_dir=MODEL_DIR,
        )

        recs_collab = recommend_collaborative(
            user_id=user_id,
            user_item_matrix=user_item_matrix,
            user_similarity_df=user_neighbors_df,
            articles_df=articles_df,
            top_n=top_n,
            model_dir=MODEL_DIR,
        )

        recs_hybrid, alpha, beta = recommend_hybrid(
            user_id=user_id,
            user_item_matrix=user_item_matrix,
            article_embeddings=article_embeddings,
            articles_df=articles_df,
            user_similarity_df=user_neighbors_df,
            top_n=top_n,
            model_dir=MODEL_DIR,
        )

        result = {
            "user_id": user_id,
            "recommendations": {
                "content": recs_content.to_dict(orient="records") if recs_content is not None and len(recs_content) > 0 else [],
                "collab": recs_collab.to_dict(orient="records") if recs_collab is not None and len(recs_collab) > 0 else [],
                "hybrid": recs_hybrid.to_dict(orient="records") if recs_hybrid is not None and len(recs_hybrid) > 0 else [],
            },
            "weights": {
                "alpha": float(alpha),
                "beta": float(beta),
            },
        }

        return func.HttpResponse(
            safe_json_dumps(result),
            mimetype="application/json",
            status_code=200,
        )

    except Exception as e:
        print(f"❌ Error while processing all recommendations: {e}")
        print(f"❌ Traceback: {traceback.format_exc()}")
        return func.HttpResponse(
            safe_json_dumps({"error": "Internal server error", "details": str(e)}),
            mimetype="application/json",
            status_code=500,
        )


@app.route(route="diagnostic", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def diagnostic(req: func.HttpRequest) -> func.HttpResponse:
    """Diagnostic endpoint to check model loading status"""
    try:
        # Check if imports are loaded
        imports_status = "✅ Loaded" if IMPORTS_LOADED else "❌ Not loaded"
        
        # Check if models are ready
        models_status = "✅ Ready" if _models_ready() else "❌ Not ready"
        
        # Get model info if available
        model_info = {}
        if _models_ready():
            try:
                model_info = {
                    "users_count": len(_user_similarity_topk) if _user_similarity_topk is not None else 0,
                    "items_count": _user_item_matrix.shape[1] if _user_item_matrix is not None else 0,
                    "articles_count": len(_articles_df) if _articles_df is not None else 0,
                    "embeddings_shape": _article_embeddings.shape if _article_embeddings is not None else None
                }
            except:
                model_info = {"error": "Could not get model info"}
        
        result = {
            "status": "success",
            "timestamp": str(datetime.now()),
            "imports": imports_status,
            "models": models_status,
            "model_info": model_info,
            "environment_vars": {
                "DATA_BASE_DIR": os.environ.get("DATA_BASE_DIR", "Not set"),
                "MODEL_DIR": os.environ.get("MODEL_DIR", "Not set"),
                "AZURE_STORAGE_CONNECTION_STRING": "Set" if os.environ.get("AZURE_STORAGE_CONNECTION_STRING") else "Not set"
            }
        }
        
        return func.HttpResponse(
            safe_json_dumps(result),
            mimetype="application/json",
            status_code=200,
        )
        
    except Exception as e:
        return func.HttpResponse(
            safe_json_dumps({"error": f"Diagnostic error: {str(e)}"}),
            mimetype="application/json",
            status_code=500,
        )
