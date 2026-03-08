import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pickle

from app.clustering.fuzzy_cluster import FuzzyCluster

print("Loading embeddings...")

embeddings = np.load("data/document_embeddings.npy")

print("Embeddings shape:", embeddings.shape)

cluster_model = FuzzyCluster(embeddings, n_clusters=10)

centers, membership = cluster_model.train()

print("Cluster centers:", centers.shape)
print("Membership matrix:", membership.shape)

with open("data/fuzzy_clusters.pkl", "wb") as f:
    pickle.dump({
        "centers": centers,
        "membership": membership
    }, f)

print("Fuzzy clusters saved to data/fuzzy_clusters.pkl")