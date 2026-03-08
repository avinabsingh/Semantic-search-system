import numpy as np


class SemanticCache:

    def __init__(self, similarity_threshold=0.90):

        self.cache = []

        self.similarity_threshold = similarity_threshold

        self.hit_count = 0
        self.miss_count = 0

    def cosine_similarity(self, a, b):

        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def lookup(self, query_embedding):

        best_similarity = 0
        best_entry = None

        for entry in self.cache:

            sim = self.cosine_similarity(query_embedding, entry["embedding"])

            if sim > best_similarity:
                best_similarity = sim
                best_entry = entry

        if best_similarity >= self.similarity_threshold:

            self.hit_count += 1

            return True, best_entry, best_similarity

        self.miss_count += 1

        return False, None, best_similarity

    def store(self, query, embedding, result, cluster):

        self.cache.append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })

    def stats(self):

        total = len(self.cache)

        hits = self.hit_count
        misses = self.miss_count

        hit_rate = hits / (hits + misses) if (hits + misses) > 0 else 0

        return {
            "total_entries": total,
            "hit_count": hits,
            "miss_count": misses,
            "hit_rate": hit_rate
        }

    def clear(self):

        self.cache = []
        self.hit_count = 0
        self.miss_count = 0