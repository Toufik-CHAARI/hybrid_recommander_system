# recommender/recommend_hybrid_v2.py
import os
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from recommender.recommend_content_v2 import recommend_content_based
from recommender.recommend_collab import recommend_collaborative


def _load_user_norm(user_id: int, user_item_matrix, model_dir: str = "models"):
    if hasattr(user_item_matrix, "index"):
        if user_id not in user_item_matrix.index:
            return 0.0, np.array([])
        uvec = user_item_matrix.loc[user_id].values
        all_norms = np.linalg.norm(user_item_matrix.values, axis=1)
    else:
        # Handle both blob URLs and local paths
        if model_dir.startswith('http'):
            # For blob URLs, we need to download the file first using Azure Storage SDK
            import tempfile
            import os
            from azure.storage.blob import BlobServiceClient
            
            # Get storage connection string from environment
            connection_string = os.environ.get('AZURE_STORAGE_CONNECTION_STRING')
            if not connection_string:
                raise ValueError("AZURE_STORAGE_CONNECTION_STRING not found in environment")
            
            # Parse URL to get container and blob name
            if 'blob.core.windows.net/' in model_dir:
                parts = model_dir.split('blob.core.windows.net/')
                if len(parts) == 2:
                    container_and_path = parts[1]
                    container, path = container_and_path.split('/', 1)
                    blob_name = f"{path}/id_mappings.json"
                    
                    # Create blob service client and download
                    blob_service_client = BlobServiceClient.from_connection_string(connection_string)
                    blob_client = blob_service_client.get_blob_client(container=container, blob=blob_name)
                    
                    # Download to temporary file
                    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as tmp_file:
                        tmp_path = tmp_file.name
                    
                    try:
                        with open(tmp_path, "wb") as download_file:
                            download_file.write(blob_client.download_blob().readall())
                        
                        with open(tmp_path, "r") as f:
                            mp = json.load(f)
                    finally:
                        os.unlink(tmp_path)
                else:
                    raise ValueError(f"Invalid blob URL format: {model_dir}")
            else:
                raise ValueError(f"Not a blob storage URL: {model_dir}")
        else:
            # Local path
            with open(os.path.join(model_dir, "id_mappings.json"), "r") as f:
                mp = json.load(f)
        user_to_idx = {int(k): int(v) for k, v in mp["user_to_idx"].items()}
        if user_id not in user_to_idx:
            return 0.0, np.array([])
        uidx = user_to_idx[user_id]
        uvec = user_item_matrix[uidx].toarray().ravel()
        all_norms = np.sqrt(user_item_matrix.multiply(user_item_matrix).sum(axis=1)).A1
    return float(np.linalg.norm(uvec)), all_norms


def get_adaptive_weights_sigmoid(
    user_id: int,
    user_item_matrix,
    mid_point: float = 0.15,  # Increased from 0.024 to 0.15
    steepness: float = 1.5,   # Reduced from 2.0 to 1.5
    model_dir: str = "models",
):
    """alpha (content), beta (collab), alpha+beta=1"""
    user_norm, all_norms = _load_user_norm(user_id, user_item_matrix, model_dir)
    if all_norms.size == 0:
        return 1.0, 0.0
    norm_min, norm_max = float(all_norms.min()), float(all_norms.max())
    normalized = (user_norm - norm_min) / (norm_max - norm_min + 1e-8)
    beta = 1.0 / (1.0 + np.exp(-steepness * (normalized - mid_point)))
    alpha = 1.0 - beta
    return float(alpha), float(beta)


def recommend_hybrid(
    user_id: int,
    user_item_matrix,
    article_embeddings: np.ndarray,
    articles_df: pd.DataFrame,
    user_similarity_df: pd.DataFrame,
    top_n: int = 5,
    alpha: float = None,
    beta: float = None,
    exclude_read: bool = True,
    use_adaptive_weights: bool = True,
    model_dir: str = "models",
):
    """
    Mélange rangé (rank blending) entre contenu et collaboratif.
    Retourne (df, alpha, beta) où df = ['article_id','category_id','words_count','hybrid_score']
    """
    if use_adaptive_weights and (alpha is None or beta is None):
        alpha, beta = get_adaptive_weights_sigmoid(user_id, user_item_matrix, model_dir=model_dir)
    elif alpha is None or beta is None:
        alpha, beta = 0.7, 0.3

    s = alpha + beta
    if abs(s - 1.0) > 1e-6:
        alpha, beta = alpha / s, beta / s

    # Récupérer les deux listes
    content_top_n = top_n
    collab_top_n = top_n if beta >= 0.99 else top_n * 3

    recs_content = recommend_content_based(
        user_id=user_id,
        user_item_matrix=user_item_matrix,
        article_embeddings=article_embeddings,
        articles_df=articles_df,
        top_n=content_top_n,
        exclude_read=exclude_read,
        model_dir=model_dir,
    )

    recs_collab = recommend_collaborative(
        user_id=user_id,
        user_item_matrix=user_item_matrix,
        user_similarity_df=user_similarity_df,
        articles_df=articles_df,
        top_n=collab_top_n,
        exclude_read=exclude_read,
        model_dir=model_dir,
    )

    # Cas limites
    if len(recs_content) == 0 and len(recs_collab) == 0:
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "hybrid_score"]), alpha, beta

    if len(recs_content) == 0:
        out = recs_collab.copy()
        out["hybrid_score"] = out["weighted_score"].astype(float)
        return out.head(top_n)[["article_id", "category_id", "words_count", "hybrid_score"]], alpha, beta

    if len(recs_collab) == 0:
        out = recs_content.copy()
        out["hybrid_score"] = out["cosine_score"].astype(float)
        return out.head(top_n)[["article_id", "category_id", "words_count", "hybrid_score"]], alpha, beta

    # Rank blending : 1/(rank)
    rc = recs_content.reset_index(drop=True).copy()
    rc["content_rank"] = 1.0 / (rc.index + 1)

    rl = recs_collab.reset_index(drop=True).copy()
    rl["collab_rank"] = 1.0 / (rl.index + 1)

    merged = pd.merge(
        rc[["article_id", "category_id", "words_count", "content_rank"]],
        rl[["article_id", "category_id", "words_count", "collab_rank"]],
        on=["article_id", "category_id", "words_count"],
        how="outer",
    ).fillna(0.0)

    if alpha >= 0.99:
        merged["hybrid_score"] = merged["content_rank"]
    elif beta >= 0.99:
        merged["hybrid_score"] = merged["collab_rank"]
    else:
        merged["hybrid_score"] = alpha * merged["content_rank"] + beta * merged["collab_rank"]

    out = merged.sort_values("hybrid_score", ascending=False).head(top_n).reset_index(drop=True)
    return out[["article_id", "category_id", "words_count", "hybrid_score"]], alpha, beta
