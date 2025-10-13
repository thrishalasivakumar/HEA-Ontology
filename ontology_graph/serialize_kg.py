import networkx as nx
import pickle

# Load the GraphML created from NER
graphml_path = "hea_knowledge_graph.graphml"
graph = nx.read_graphml(graphml_path)

print(f"Graph loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

# Serialize as pickle for fast loading
pkl_path = "hea_knowledge_graph.pkl"
with open(pkl_path, "wb") as f:
    pickle.dump(graph, f)

print(f"Graph serialized at {pkl_path}")