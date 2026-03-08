import numpy as np
import skfuzzy as fuzz


class FuzzyCluster:

    def __init__(self, embeddings, n_clusters=10):
        """
        Fuzzy clustering for document embeddings
        """

        self.embeddings = embeddings
        self.n_clusters = n_clusters

    def train(self):

        print("Running fuzzy clustering...")

        data = self.embeddings.T

        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data,
            c=self.n_clusters,
            m=2,
            error=0.005,
            maxiter=1000,
            init=None
        )

        self.centers = cntr
        self.membership = u

        print("Fuzzy clustering complete")

        return cntr, u