# recommender/recommend_collab.py
import os
import json
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def _load_mappings(model_dir: str):
    """Load user/article id mappings and build idx→article helper."""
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
        mapping_path = os.path.join(model_dir, "id_mappings.json")
        with open(mapping_path, "r") as f:
            mp = json.load(f)
    
    user_to_idx = {int(k): int(v) for k, v in mp["user_to_idx"].items()}
    article_to_idx = {int(k): int(v) for k, v in mp["article_to_idx"].items()}
    idx_to_article = {v: k for k, v in article_to_idx.items()}
    return user_to_idx, article_to_idx, idx_to_article


def recommend_collaborative(
    user_id: int,
    user_item_matrix,
    user_similarity_df: pd.DataFrame,
    articles_df: pd.DataFrame,
    top_n: int = 5,
    exclude_read: bool = True,
    debug: bool = False,
    model_dir: str = "models",
) -> pd.DataFrame:
    """
    User–User collaborative recommendations using precomputed Top-K neighbors.

    Inputs
    ------
    user_id : external user id (the same ids present in your clicks and parquet)
    user_item_matrix : scipy.sparse.csr_matrix  (users x items) with engagement weights
                       (DataFrame also supported, but CSR is recommended)
    user_similarity_df : DataFrame with columns [user_id, neighbor_id, similarity]
                         IMPORTANT: these must be external IDs (as produced by the pipeline)
    articles_df : DataFrame with at least ['article_id', 'category_id', 'words_count']
    top_n : number of items to return
    exclude_read : whether to filter out items the user already interacted with
    debug : verbose prints
    model_dir : directory containing id_mappings.json

    Output
    ------
    DataFrame columns: ['article_id', 'category_id', 'words_count', 'weighted_score']
    Sorted by 'weighted_score' descending.
    """
    # ---- load mappings
    try:
        user_to_idx, article_to_idx, idx_to_article = _load_mappings(model_dir)
    except FileNotFoundError:
        if debug:
            print("⚠️ id_mappings.json not found in", model_dir)
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])

    # ---- check user
    if user_id not in user_to_idx:
        if debug:
            print(f"⚠️ Unknown user_id {user_id}")
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])
    user_idx = user_to_idx[user_id]

    # ---- neighbors for this user (already external IDs)
    sim = user_similarity_df[user_similarity_df["user_id"] == user_id]
    if sim.empty:
        if debug:
            print("⚠️ No neighbors found for user", user_id)
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])

    # drop self, keep strongest few (use 5 neighbors for scoring to reduce noise)
    sim = sim[sim["neighbor_id"] != user_id].sort_values("similarity", ascending=False).head(5)
    if sim.empty:
        if debug:
            print("⚠️ Only self-similarity found for user", user_id)
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])

    neighbor_ids = sim["neighbor_id"].astype(int).tolist()
    neighbor_wts = sim["similarity"].astype(float).tolist()

    # map neighbor external ids → internal row indices
    sim_indices, sim_weights = [], []
    for nid, w in zip(neighbor_ids, neighbor_wts):
        if nid in user_to_idx:
            sim_indices.append(user_to_idx[nid])
            sim_weights.append(w)

    if not sim_indices:
        if debug:
            print("⚠️ No valid neighbors present in user_to_idx for user", user_id)
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])

    # ---- compute weighted item scores
    if isinstance(user_item_matrix, csr_matrix):
        scores = np.zeros(user_item_matrix.shape[1], dtype=np.float64)
        for si, w in zip(sim_indices, sim_weights):
            # each neighbor's vector times its similarity weight
            scores += user_item_matrix[si].toarray().ravel() * float(w)

        # optional: exclude already-read items
        if exclude_read:
            user_read_vec = user_item_matrix[user_idx].toarray().ravel()
            read_idx = np.where(user_read_vec > 0)[0]
            scores[read_idx] = -np.inf

        # select top_n indices
        if not np.isfinite(scores).any():
            return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])
        top_idx = np.argpartition(-scores, min(top_n, scores.size - 1))[:top_n]
        # sort these by score
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        # map to external article ids
        top_article_ids = [int(idx_to_article[i]) for i in top_idx]
        score_map = {int(idx_to_article[i]): float(scores[i]) for i in top_idx}
    else:
        # Dense DataFrame (legacy support)
        weighted = user_item_matrix.iloc[sim_indices].T.dot(np.array(sim_weights, dtype=np.float64))
        scores = weighted.values
        if exclude_read:
            user_read_vec = user_item_matrix.iloc[user_idx].values
            read_idx = np.where(user_read_vec > 0)[0]
            scores[read_idx] = -np.inf
        if not np.isfinite(scores).any():
            return pd.DataFrame(columns=["article_id", "category_id", "words_count", "weighted_score"])
        top_idx = np.argpartition(-scores, min(top_n, len(scores) - 1))[:top_n]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        top_article_ids = [int(idx_to_article[i]) for i in top_idx]
        score_map = {int(idx_to_article[i]): float(scores[i]) for i in top_idx}

    # ---- assemble result with metadata
    subset = articles_df[articles_df["article_id"].isin(top_article_ids)][
        ["article_id", "category_id", "words_count"]
    ].copy()
    subset["weighted_score"] = subset["article_id"].map(score_map).astype(float)
    subset = subset.sort_values("weighted_score", ascending=False).head(top_n).reset_index(drop=True)

    if debug:
        print(f"✅ Generated {len(subset)} collaborative recs for user {user_id}")
    return subset
