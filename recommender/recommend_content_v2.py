# recommender/recommend_content_v2.py
import os
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


def _load_mappings(model_dir: str):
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
    article_to_idx = {int(k): int(v) for k, v in mp["article_to_idx"].items()}
    idx_to_article = {v: k for k, v in article_to_idx.items()}
    return user_to_idx, article_to_idx, idx_to_article


def recommend_content_based(
    user_id: int,
    user_item_matrix,
    article_embeddings: np.ndarray,
    articles_df: pd.DataFrame,
    top_n: int = 5,
    exclude_read: bool = True,
    debug: bool = False,
    model_dir: str = "models",
) -> pd.DataFrame:
    """
    Recommandation basée contenu (embeddings d'articles).
    Pré-requis : article_embeddings est aligné ligne-à-ligne avec articles_df.
    Sortie : ['article_id','category_id','words_count','cosine_score']
    """
    if article_embeddings is None or len(article_embeddings) == 0:
        if debug:
            print("⚠️ Pas d'embeddings fournis.")
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "cosine_score"])

    user_to_idx, article_to_idx, idx_to_article = _load_mappings(model_dir)

    # Récupère les articles cliqués par l'utilisateur
    clicked_articles = []
    if hasattr(user_item_matrix, "index"):
        # Dense DataFrame
        if user_id in user_item_matrix.index:
            urow = user_item_matrix.loc[user_id]
            clicked_articles = urow[urow != 0].index.astype(int).tolist()
    else:
        # CSR
        if user_id in user_to_idx:
            uidx = user_to_idx[user_id]
            urow = user_item_matrix[uidx]
            clicked_idx = urow.nonzero()[1]
            clicked_articles = [idx_to_article[i] for i in clicked_idx if i in idx_to_article]

    # Fallback popularité si aucun clic
    if len(clicked_articles) == 0:
        if hasattr(user_item_matrix, "index"):
            pop = (user_item_matrix != 0).sum(axis=0).sort_values(ascending=False)
            popular = pop.head(top_n * 3).index.astype(int).tolist()
        else:
            pop = pd.Series(
                user_item_matrix.getnnz(axis=0),
                index=[idx_to_article[i] for i in range(user_item_matrix.shape[1])]
            ).sort_values(ascending=False)
            popular = pop.head(top_n * 3).index.astype(int).tolist()

        available = articles_df[articles_df["article_id"].isin(popular)]
        if len(available) > 0:
            recs = available.head(top_n)[["article_id", "category_id", "words_count"]].copy()
            recs["cosine_score"] = 0.5
            return recs
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "cosine_score"])

    # Map article_id -> rang (index) dans articles_df (et embeddings)
    id_to_row = {int(a): int(i) for i, a in enumerate(articles_df["article_id"].astype(int).tolist())}
    clicked_articles = [int(a) for a in clicked_articles if int(a) in id_to_row]
    if len(clicked_articles) == 0:
        return pd.DataFrame(columns=["article_id", "category_id", "words_count", "cosine_score"])

    rows = [id_to_row[a] for a in clicked_articles]
    clicked_emb = article_embeddings[rows]
    sims = cosine_similarity(clicked_emb, article_embeddings)  # (#clicked x Narticles)
    avg_sims = np.mean(sims, axis=0)

    if exclude_read:
        for r in rows:
            avg_sims[r] = -np.inf  # exclure lus

    # Top-N sur la moyenne des similarités
    n = min(top_n, avg_sims.size - 1)
    top_rows = np.argpartition(-avg_sims, n)[:top_n]
    top_rows = top_rows[np.argsort(-avg_sims[top_rows])]

    cands = articles_df.iloc[top_rows][["article_id", "category_id", "words_count"]].copy()
    cands["cosine_score"] = cands["article_id"].map(
        {int(articles_df.iloc[i]["article_id"]): float(avg_sims[i]) for i in top_rows}
    )
    cands = cands.sort_values("cosine_score", ascending=False).reset_index(drop=True)
    return cands
