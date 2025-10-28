# recommender/model_updater.py
import os
import json
import pandas as pd
from scipy.sparse import load_npz


def load_collaborative_model(model_dir: str):
    """
    Load collaborative filtering models from the model directory.
    
    Args:
        model_dir: Path to directory containing model files
        
    Returns:
        tuple: (user_item_matrix, user_similarity_df)
            - user_item_matrix: scipy.sparse.csr_matrix
            - user_similarity_df: pandas.DataFrame with columns [user_id, neighbor_id, similarity]
    """
    # Load user-item matrix
    matrix_path = os.path.join(model_dir, "user_item_matrix.npz")
    if not os.path.exists(matrix_path):
        raise FileNotFoundError(f"User-item matrix not found at {matrix_path}")
    
    user_item_matrix = load_npz(matrix_path)
    
    # Load user similarity data
    similarity_path = os.path.join(model_dir, "user_similarity_topk.parquet")
    if not os.path.exists(similarity_path):
        raise FileNotFoundError(f"User similarity data not found at {similarity_path}")
    
    user_similarity_df = pd.read_parquet(similarity_path)
    
    print(f"✅ Loaded collaborative model:")
    print(f"   - User-item matrix: {user_item_matrix.shape}")
    print(f"   - User similarities: {len(user_similarity_df)} pairs")
    
    return user_item_matrix, user_similarity_df
