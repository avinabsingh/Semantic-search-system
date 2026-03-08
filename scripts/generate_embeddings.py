import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np

from app.embeddings.embedder import Embedder

print("Loading cleaned dataset...")

# Load dataset
df = pd.read_csv("data/newsgroups_cleaned.csv")

# Remove NaN or empty documents
df = df.dropna(subset=["text"])
df = df[df["text"].astype(str).str.strip() != ""]

# Convert all documents to string
texts = df["text"].astype(str).tolist()

print("Total valid documents:", len(texts))

# Load embedding model
embedder = Embedder()

print("Generating embeddings...")

# Generate embeddings
embeddings = embedder.embed_texts(texts)

print("Embeddings shape:", embeddings.shape)

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Save embeddings
np.save("data/document_embeddings.npy", embeddings)

print("Embeddings saved to data/document_embeddings.npy")