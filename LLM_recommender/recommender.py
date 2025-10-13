# qa_recommender/recommender.py
import os
import numpy as np
from node2vec import Node2Vec
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import pickle

EMBED_PATH = "output/embeddings.node2vec.pkl"

class Recommender:
    # Initialize recommender with an optional NetworkX graph
    def __init__(self, nx_graph: nx.Graph = None):
        self.g = nx_graph
        self.model = None
        self.embeddings = {}

    # Train Node2Vec embeddings from the graph
    def fit_node2vec(self, dimensions=64, walk_length=10, num_walks=100, workers=2):
        if self.g is None:
            raise ValueError("Graph not set")
        node2vec = Node2Vec(self.g, dimensions=dimensions, walk_length=walk_length, num_walks=num_walks, workers=workers)
        self.model = node2vec.fit(window=10, min_count=1)
        
        for n in self.g.nodes():
            if n in self.model.wv:
                self.embeddings[n] = self.model.wv[n]
        
        with open(EMBED_PATH, "wb") as f:
            pickle.dump(self.embeddings, f)

    # Load precomputed embeddings from disk
    def load_embeddings(self, path=EMBED_PATH):
        import pickle
        with open(path, "rb") as f:
            self.embeddings = pickle.load(f)

    # Recommend top-k similar nodes using cosine similarity on embeddings
    def recommend_similar(self, node_name, topk=5):
        if node_name not in self.embeddings:
            return []
        target = self.embeddings[node_name].reshape(1, -1)
        nodes = list(self.embeddings.keys())
        X = np.vstack([self.embeddings[n] for n in nodes])
        sims = cosine_similarity(target, X)[0]
        idxs = sims.argsort()[::-1]
        results = []
        for i in idxs[1: topk+1]:
            results.append((nodes[i], float(sims[i])))
        return results
