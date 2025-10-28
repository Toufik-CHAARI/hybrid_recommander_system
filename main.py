# main.py
import azure.functions as func
import json
import os
import pandas as pd
import pickle

from recommender.recommend_content_v2 import recommend_content_based
from recommender.recommend_collab import recommend_collaborative
from recommender.recommend_hybrid_v2 import recommend_hybrid
from recommender.model_updater import load_collaborative_model

# -----------------------------------------------------
# 🧩 PATH CONFIGURATION
# -----------------------------------------------------
BASE_DIR = "/home/site/wwwroot/data"
MODEL_DIR = os.path.join(BASE_DIR, "models")

# -----------------------------------------------------
# ⚡ LOAD MODELS (done once at startup)
# -----------------------------------------------------
print("🚀 Loading recommender models...")

# Load article metadata and embeddings
articles_df = pd.read_csv(os.path.join(BASE_DIR, "articles_metadata.csv"))
with open(os.path.join(BASE_DIR, "articles_embeddings.pickle"), "rb") as f:
    article_embeddings = pickle.load(f)

# Load collaborative models (user-item + similarity)
user_item_matrix, user_similarity_df = load_collaborative_model(MODEL_DIR)

# Optional: load a small sample of click history if available
clicks_df_path = os.path.join(BASE_DIR, "clicks_sample.csv")
if os.path.exists(clicks_df_path):
    clicks_df = pd.read_csv(clicks_df_path)
else:
    clicks_df = pd.DataFrame(columns=["user_id", "click_article_id"])

print("✅ Models loaded successfully.")

# -----------------------------------------------------
# ☁️ MAIN HTTP TRIGGER FUNCTION
# -----------------------------------------------------
def main(req: func.HttpRequest) -> func.HttpResponse:
    """
    Azure Function entry point.

    Query parameters:
    - user_id (int): ID of the user
    - method (str): "content" | "collab" | "hybrid"
    - top_n (int, optional): number of recommendations to return (default=5)
    """
    try:
        user_id = int(req.params.get("user_id"))
    except (TypeError, ValueError):
        return func.HttpResponse(
            json.dumps({"error": "Missing or invalid 'user_id' parameter."}),
            mimetype="application/json",
            status_code=400,
        )

    method = req.params.get("method", "content").lower()
    top_n = int(req.params.get("top_n", 5))

    print(f"🎯 API request → user_id={user_id}, method={method}")

    # -----------------------------------------------------
    # 🔍 Compute recommendations
    # -----------------------------------------------------
    try:
        if method == "content":
            recs = recommend_content_based(
                user_id,
                user_item_matrix,
                article_embeddings,
                articles_df,
                top_n=top_n,
                model_dir=MODEL_DIR
            )

        elif method == "collab":
            recs = recommend_collaborative(
                user_id,
                user_item_matrix,
                user_similarity_df,
                articles_df,
                top_n=top_n,
                model_dir=MODEL_DIR
            )

        elif method == "hybrid":
            recs, alpha, beta = recommend_hybrid(
                user_id,
                user_item_matrix,
                article_embeddings,
                articles_df,
                user_similarity_df,
                top_n=top_n,
                model_dir=MODEL_DIR
            )
        else:
            return func.HttpResponse(
                json.dumps({"error": "Invalid method. Use 'content', 'collab', or 'hybrid'."}),
                mimetype="application/json",
                status_code=400,
            )

        # -----------------------------------------------------
        # ✅ Return JSON response
        # -----------------------------------------------------
        if recs is None or len(recs) == 0:
            result = {"user_id": user_id, "method": method, "recommendations": []}
        else:
            result = {
                "user_id": user_id,
                "method": method,
                "recommendations": recs.to_dict(orient="records"),
            }

        return func.HttpResponse(
            json.dumps(result, ensure_ascii=False),
            mimetype="application/json",
            status_code=200,
        )

    except Exception as e:
        print(f"❌ Error while processing recommendation: {e}")
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=500,
        )
