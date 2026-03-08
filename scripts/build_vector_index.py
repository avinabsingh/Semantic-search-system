import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pickle

from app.vectorstore.vector_db import VectorDB

print("Loading embeddings...")

embeddings = np.load("data/document_embeddings.npy")

print("Total embeddings:", embeddings.shape)

print("Building FAISS index...")

vector_db = VectorDB(embeddings)

print("Saving vector index...")

with open("data/vector_index.pkl", "wb") as f:
    pickle.dump(vector_db, f)

print("Vector index saved to data/vector_index.pkl")