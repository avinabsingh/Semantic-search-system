from fastapi import APIRouter
import numpy as np
import pickle
import pandas as pd

from app.embeddings.embedder import Embedder
from app.cache.semantic_cache import SemanticCache

router = APIRouter()

# Load dataset
df = pd.read_csv("data/newsgroups_cleaned.csv")

# Load embeddings
embeddings = np.load("data/document_embeddings.npy")

# Load FAISS index
with open("data/vector_index.pkl", "rb") as f:
    vector_db = pickle.load(f)

# Load clustering results
with open("data/fuzzy_clusters.pkl", "rb") as f:
    cluster_data = pickle.load(f)

membership = cluster_data["membership"]

embedder = Embedder()
cache = SemanticCache()


@router.post("/query")
def query_system(body: dict):

    query = body["query"]

    # Convert query to embedding
    query_embedding = embedder.embed_texts([query])[0]

    # Check semantic cache
    hit, entry, similarity = cache.lookup(query_embedding)

    if hit:
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(similarity),
            "result": entry["result"],
            "dominant_cluster": entry["cluster"]
        }

    # Search vector DB
    distances, indices = vector_db.search(query_embedding, k=3)

    doc_index = indices[0]
    result_text = df.iloc[doc_index]["text"]

    # Determine dominant cluster
    cluster_probs = membership[:, doc_index]
    dominant_cluster = int(np.argmax(cluster_probs))

    # Store result in cache
    cache.store(query, query_embedding, result_text, dominant_cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": float(distances[0]),
        "result": result_text,
        "dominant_cluster": dominant_cluster
    }


@router.get("/cache/stats")
def cache_stats():
    return cache.stats()


@router.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}