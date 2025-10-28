# ============================================================
# Google Colab: Build CF artifacts for MVP
# Outputs:
#   - models/id_mappings.json
#   - models/user_item_matrix.npz
#   - models/user_similarity_topk.parquet   (external IDs)
# ============================================================

# --- (optional) Mount Drive if your data is there ---
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# -----------------------------
# Config — EDIT THESE PATHS
# -----------------------------
import os, gc, json, numpy as np, pandas as pd, psutil
from scipy.sparse import csr_matrix, vstack, hstack, save_npz, load_npz

BASE_DIR   = "/content/drive/MyDrive/Colab_Notebooks/PROJET10/news-portal-user-interactions-by-globocom"
CLICKS_DIR = os.path.join(BASE_DIR, "clicks")           # folder of clicks_hour_*.csv
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Pipeline params
CHUNK_SIZE_FILES   = 10      # how many click files to process per pass
SAMPLE_RATIO       = 1.0     # 1.0 = all data; use 0.2 for a quick test
SESSION_IDLE_CAP   = 30 * 60 * 1000  # 30 minutes in ms (cap dwell)
EPSILON            = 1e-3
DTYPE              = np.float32

# Similarity params
TOP_K              = 50      # top-K neighbors per user
SVD_COMPONENTS     = 64      # 64/128 are good tradeoffs
BATCH_USERS        = 10000   # batch for neighbor search on SVD space
RANDOM_STATE       = 42

# ============================================================
# Helpers
# ============================================================
def mem():
    import psutil, os
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

def print_memory_usage():
    print(f"💾 Memory usage: {mem():.1f} MB")

def quick_diag(sparse_mtx):
    dense_norms = np.sqrt(sparse_mtx.multiply(sparse_mtx).sum(axis=1)).A1
    zero = int((dense_norms == 0).sum())
    pct = 100 * zero / len(dense_norms) if len(dense_norms) else 0
    print(f"👥 Users: {sparse_mtx.shape[0]:,} | Zero-norm: {zero:,} ({pct:.2f}%) | Mean norm: {dense_norms.mean():.3f}")

# ============================================================
# Ingestion with engagement weighting
# ============================================================
def load_clicks_data_colab(clicks_dir, file_list, sample_ratio=1.0):
    dfs = []
    for fname in file_list:
        fpath = os.path.join(clicks_dir, fname)
        df = pd.read_csv(fpath, usecols=["user_id","session_id","click_article_id","click_timestamp"])
        if sample_ratio < 1.0:
            df = df.sample(frac=sample_ratio, random_state=42)
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True).dropna()
    # types & sort
    data["user_id"] = data["user_id"].astype(np.int64)
    data["click_article_id"] = data["click_article_id"].astype(np.int64)
    data["click_timestamp"] = data["click_timestamp"].astype(np.int64)
    data = data.sort_values(["user_id","session_id","click_timestamp"]).reset_index(drop=True)

    # dwell time (cap & sanitize)
    data["next_ts"]   = data.groupby(["user_id","session_id"])["click_timestamp"].shift(-1)
    data["dwell"]     = data["next_ts"] - data["click_timestamp"]
    med = data["dwell"].median(skipna=True)
    data["dwell"] = data["dwell"].fillna(med)
    data.loc[data["dwell"] < 0, "dwell"] = med
    data.loc[data["dwell"] > SESSION_IDLE_CAP, "dwell"] = SESSION_IDLE_CAP

    # engagement (per-user max normalization with floor)
    data["engagement"] = data.groupby("user_id")["dwell"].transform(lambda x: x / (x.max() + 1e-6))
    data["engagement"] = np.maximum(data["engagement"], EPSILON)

    print(f"📊 Loaded {len(data):,} interactions | 👥 {data['user_id'].nunique():,} users | 📰 {data['click_article_id'].nunique():,} articles")
    return data[["user_id","click_article_id","engagement"]]

# ============================================================
# Incremental matrix build (CSR) + mappings
# ============================================================
def _ensure_shape(sparse_mtx, n_users, n_items):
    u_old, i_old = sparse_mtx.shape
    if n_users > u_old:
        sparse_mtx = vstack([sparse_mtx, csr_matrix((n_users - u_old, i_old))], format="csr")
    if n_items > i_old:
        sparse_mtx = hstack([sparse_mtx, csr_matrix((sparse_mtx.shape[0], n_items - i_old))], format="csr").tocsr()
    return sparse_mtx

def _build_chunk_sparse(chunk_df, user_to_idx, article_to_idx, chunk_size=100000):
    rows, cols, data = [], [], []
    for i in range(0, len(chunk_df), chunk_size):
        g = chunk_df.iloc[i:i+chunk_size].groupby(["user_id","click_article_id"])["engagement"].mean()
        for (uid, aid), w in g.items():
            rows.append(user_to_idx[int(uid)])
            cols.append(article_to_idx[int(aid)])
            data.append(float(w))
    return csr_matrix((data, (rows, cols)), shape=(len(user_to_idx), len(article_to_idx)), dtype=DTYPE)

def update_collaborative_model_colab_cumulative(new_data, model_dir=MODEL_DIR):
    os.makedirs(model_dir, exist_ok=True)
    mtx_path = os.path.join(model_dir, "user_item_matrix.npz")
    map_path = os.path.join(model_dir, "id_mappings.json")

    existing = None
    user_to_idx, article_to_idx = {}, {}

    if os.path.exists(mtx_path) and os.path.exists(map_path):
        existing = load_npz(mtx_path).astype(DTYPE)
        with open(map_path, "r") as f:
            mp = json.load(f)
        user_to_idx    = {int(k): int(v) for k, v in mp["user_to_idx"].items()}
        article_to_idx = {int(k): int(v) for k, v in mp["article_to_idx"].items()}

    # extend mappings with new ids
    for uid in new_data["user_id"].unique():
        uid = int(uid)
        if uid not in user_to_idx:
            user_to_idx[uid] = len(user_to_idx)
    for aid in new_data["click_article_id"].unique():
        aid = int(aid)
        if aid not in article_to_idx:
            article_to_idx[aid] = len(article_to_idx)

    # init/resize sparse
    if existing is None:
        existing = csr_matrix((len(user_to_idx), len(article_to_idx)), dtype=DTYPE)
    existing = _ensure_shape(existing, len(user_to_idx), len(article_to_idx))

    # add chunk
    valid = new_data[new_data["engagement"] > 0]
    chunk_sparse = _build_chunk_sparse(valid, user_to_idx, article_to_idx)
    existing = (existing + chunk_sparse).tocsr()

    # save artifacts
    save_npz(mtx_path, existing)
    with open(map_path, "w") as f:
        json.dump({
            "user_to_idx": {str(k): int(v) for k, v in user_to_idx.items()},
            "article_to_idx": {str(k): int(v) for k, v in article_to_idx.items()}
        }, f)

    print("✅ Matrix updated & saved.")
    quick_diag(existing)
    print_memory_usage()
    gc.collect()
    return existing, user_to_idx, article_to_idx

# ============================================================
# FAST Top-K neighbors via SVD (+ cosine)  → external IDs parquet
# ============================================================
def compute_similarity_topk_fast_svd(
    model_dir=MODEL_DIR,
    top_k=TOP_K,
    n_components=SVD_COMPONENTS,
    batch_users=BATCH_USERS,
    random_state=RANDOM_STATE
):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    from sklearn.neighbors import NearestNeighbors

    mtx_path = os.path.join(model_dir, "user_item_matrix.npz")
    map_path = os.path.join(model_dir, "id_mappings.json")
    out_parquet = os.path.join(model_dir, "user_similarity_topk.parquet")

    X = load_npz(mtx_path).astype(np.float32)  # (U x I)
    with open(map_path, "r") as f:
        mp = json.load(f)
    user_to_idx = {int(k): int(v) for k, v in mp["user_to_idx"].items()}
    idx_to_user = {v: k for k, v in user_to_idx.items()}

    n_users = X.shape[0]
    print(f"⚙️ Building neighbors: users={n_users:,} | top_k={top_k} | rank={n_components}")

    # 1) SVD to a compact user embedding
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    U = svd.fit_transform(X)  # (U x r)

    try:
        print(f"📈 SVD explained variance (sum): {svd.explained_variance_ratio_.sum():.3f}")
    except Exception:
        pass

    # 2) L2 normalize (cosine = dot)
    from sklearn.preprocessing import normalize
    U = normalize(U, norm="l2", axis=1, copy=False)

    # 3) Fit NN on compact space
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(metric="cosine", algorithm="auto")
    nn.fit(U)
    n_neighbors = min(top_k + 1, n_users)  # include self, drop later

    # 4) Query in batches and build external-ID rows
    all_chunks = []
    total_pairs = 0
    for start in range(0, n_users, batch_users):
        end = min(start + batch_users, n_users)
        block = U[start:end]
        dists, nbrs = nn.kneighbors(block, n_neighbors=n_neighbors, return_distance=True)
        sims = (1.0 - dists).astype(np.float32)

        rows = []
        for r in range(end - start):
            row_n = nbrs[r]
            row_s = sims[r]
            # drop self
            mask = row_n != (start + r)
            row_n = row_n[mask][:top_k]
            row_s = row_s[mask][:top_k]

            user_ext = int(idx_to_user[start + r])
            neighbor_exts = [int(idx_to_user[int(i)]) for i in row_n]
            if len(neighbor_exts):
                rows.append(pd.DataFrame({
                    "user_id": [user_ext]*len(neighbor_exts),
                    "neighbor_id": neighbor_exts,
                    "similarity": np.round(row_s, 6)
                }))

        if rows:
            chunk_df = pd.concat(rows, ignore_index=True)
            all_chunks.append(chunk_df)
            total_pairs += len(chunk_df)

        print(f"🧩 processed {start}:{end} | accumulated rows: {total_pairs:,}")
        del block, dists, nbrs, sims, rows
        gc.collect()

    df_all = pd.concat(all_chunks, ignore_index=True) if all_chunks else pd.DataFrame(columns=["user_id","neighbor_id","similarity"])
    df_all.to_parquet(out_parquet, index=False)
    print(f"✅ wrote {out_parquet} ({len(df_all):,} pairs)")
    del all_chunks, df_all, U, X
    gc.collect()

# ============================================================
# (Optional) DIRECT cosine on full CSR (slower, RAM-heavy)
# Keeps external IDs in parquet. 
# ============================================================
def compute_similarity_topk_direct_cosine(model_dir=MODEL_DIR, top_k=TOP_K, batch=2000):
    from sklearn.metrics.pairwise import cosine_similarity
    mtx_path = os.path.join(model_dir, "user_item_matrix.npz")
    map_path = os.path.join(model_dir, "id_mappings.json")
    out_parquet = os.path.join(model_dir, "user_similarity_topk.parquet")

    X = load_npz(mtx_path).astype(np.float32)
    with open(map_path, "r") as f:
        mp = json.load(f)
    user_to_idx = {int(k): int(v) for k, v in mp["user_to_idx"].items()}
    idx_to_user = {v: k for k, v in user_to_idx.items()}

    n_users = X.shape[0]
    print(f"⚙️ Cosine similarity (direct) for {n_users:,} users… top_k={top_k}")
    out_chunks, total_pairs = [], 0
    for start in range(0, n_users, batch):
        end = min(start + batch, n_users)
        block = X[start:end]
        sim_block = cosine_similarity(block, X)  # dense (batch x n_users)

        # top-k per row
        topk_idx = np.argpartition(-sim_block, min(top_k, sim_block.shape[1]-1), axis=1)[:, :top_k+1]
        topk_scores = np.take_along_axis(sim_block, topk_idx, axis=1)
        # drop self
        rows = []
        for r in range(end - start):
            idxs = topk_idx[r]
            scs  = topk_scores[r]
            # remove self if present
            mask = idxs != (start + r)
            idxs = idxs[mask][:top_k]
            scs  = scs[mask][:top_k]

            user_ext = int(idx_to_user[start + r])
            neighbor_exts = [int(idx_to_user[int(i)]) for i in idxs]
            rows.append(pd.DataFrame({
                "user_id": [user_ext]*len(neighbor_exts),
                "neighbor_id": neighbor_exts,
                "similarity": np.round(scs, 6)
            }))
        if rows:
            chunk_df = pd.concat(rows, ignore_index=True)
            out_chunks.append(chunk_df)
            total_pairs += len(chunk_df)

        print(f"🧩 processed {start}:{end} | accumulated rows: {total_pairs:,}")
        del block, sim_block, rows, topk_idx, topk_scores
        gc.collect()

    df_all = pd.concat(out_chunks, ignore_index=True) if out_chunks else pd.DataFrame(columns=["user_id","neighbor_id","similarity"])
    df_all.to_parquet(out_parquet, index=False)
    print(f"✅ wrote {out_parquet} ({len(df_all):,} pairs)")
    del out_chunks, df_all, X
    gc.collect()

# ============================================================
# MAIN — Build matrix + compute neighbors
# ============================================================
print("🚀 Building engagement-weighted user×item matrix…")
click_files = sorted([f for f in os.listdir(CLICKS_DIR) if f.startswith("clicks_hour_")])
print(f"📁 Total click files: {len(click_files)}")

total_interactions = 0
for i in range(0, len(click_files), CHUNK_SIZE_FILES):
    chunk_files = click_files[i:i + CHUNK_SIZE_FILES]
    print(f"\n📦 Chunk {i//CHUNK_SIZE_FILES + 1} / {len(click_files)//CHUNK_SIZE_FILES + 1}")
    print(f"📂 Files: {chunk_files[0]} → {chunk_files[-1]}")
    try:
        chunk_df = load_clicks_data_colab(CLICKS_DIR, chunk_files, sample_ratio=SAMPLE_RATIO)
        X, u2i, a2i = update_collaborative_model_colab_cumulative(chunk_df, model_dir=MODEL_DIR)
        total_interactions += len(chunk_df)
        del chunk_df
        gc.collect()
    except Exception as e:
        print(f"❌ Error in chunk: {e}")
        break

print(f"\n🎉 Processed {total_interactions:,} interactions total.")
print(f"💾 Saved: {os.path.join(MODEL_DIR, 'user_item_matrix.npz')} and {os.path.join(MODEL_DIR, 'id_mappings.json')}")

# --- Choose ONE of the following neighbor builders ---

# ✅ Fast & scalable (recommended)
compute_similarity_topk_fast_svd(
    model_dir=MODEL_DIR,
    top_k=TOP_K,
    n_components=SVD_COMPONENTS,
    batch_users=BATCH_USERS,
    random_state=RANDOM_STATE
)

# 🐢 Slower, direct cosine on full CSR (commented)
# compute_similarity_topk_direct_cosine(model_dir=MODEL_DIR, top_k=TOP_K, batch=2000)

print("✅ All requested files generated.")
