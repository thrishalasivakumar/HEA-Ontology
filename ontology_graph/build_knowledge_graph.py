import json
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).parent

TRIPLETS_OUT_PATH = Path("outputs/triplets.json")

if not TRIPLETS_OUT_PATH.exists():
    raise FileNotFoundError(f"Triplets file not found: {TRIPLETS_OUT_PATH}")

if TRIPLETS_OUT_PATH.suffix.lower() == ".jsonl":
    triplets = []
    with TRIPLETS_OUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                triplets.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: skipping malformed JSON line in {TRIPLETS_OUT_PATH}")
else:
    with TRIPLETS_OUT_PATH.open("r", encoding="utf-8") as f:
        triplets = json.load(f)

# Create a directed graph
G = nx.DiGraph()

# Add nodes and edges from triplets
for t in triplets:
    subj = t["subject"]
    obj = t["object"]
    rel = t["relation"]
    G.add_node(subj)
    G.add_node(obj)
    G.add_edge(subj, obj, relation=rel)

# Save the graph as GraphML (for Neo4j or future use) under outputs/
out_dir = Path("outputs")
out_dir.mkdir(parents=True, exist_ok=True)
graphml_path = out_dir / "hea_knowledge_graph.graphml"
nx.write_graphml(G, graphml_path)

# Also save a pickled NetworkX graph (gpickle) for fast loading later
graph_pickle_path = out_dir / "hea_knowledge_graph.gpickle"
nx.write_gpickle(G, graph_pickle_path)

print(f"Graph created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
print(f"Saved GraphML to: {graphml_path}")
print(f"Saved NetworkX gpickle to: {graph_pickle_path}")

# Check if graph is connected
if nx.is_weakly_connected(G):
    print("The graph is connected")
else:
    print("The graph is NOT connected")

# Visualize a small portion
plt.figure(figsize=(10, 8))
subgraph = G.subgraph(list(G.nodes)[:50])  # show 50 nodes only
pos = nx.spring_layout(subgraph, k=0.5)
nx.draw(subgraph, pos, with_labels=True, node_size=800, font_size=8, arrows=True)
plt.title("Knowledge Graph (sample view)")
plt.show()