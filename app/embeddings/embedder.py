from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np

"""
Embedding Module

This module loads a lightweight sentence transformer model
to convert text documents into semantic vector embeddings.

We use 'all-MiniLM-L6-v2' because it provides a good balance
between performance and computational efficiency, making it
suitable for real-time semantic search systems.
"""

class Embedder:

    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding model loaded")

    def embed_texts(self, texts):
        """
        Convert list of texts into embeddings
        """
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings