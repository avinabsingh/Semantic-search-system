import faiss
import numpy as np


class VectorDB:
    """
    Simple FAISS vector database for semantic search
    """

    def __init__(self, embeddings):

        # Convert embeddings to float32 (required by FAISS)
        self.embeddings = embeddings.astype("float32")

        dimension = self.embeddings.shape[1]

        # Create FAISS index
        self.index = faiss.IndexFlatL2(dimension)

        # Add embeddings to index
        self.index.add(self.embeddings)

        print(f"FAISS index built with {self.index.ntotal} vectors")

    def search(self, query_embedding, k=5):

        query_embedding = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query_embedding, k)

        return distances[0], indices[0]