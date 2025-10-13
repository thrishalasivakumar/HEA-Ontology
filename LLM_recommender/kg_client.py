# qa_recommender/kg_client.py
import os
import json
import networkx as nx
from py2neo import Graph, NodeMatcher

NEO4J_URL = os.getenv("NEO4J_URL", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "password")
USE_NEO4J = os.getenv("USE_NEO4J", "true").lower() in ("1","true","yes")

class KGClient:
    # Create a KG client, prefer Neo4j if available otherwise use NetworkX
    def __init__(self, ner_json_path="output/ner_results.json", graphml_path=None):
        self.ner_json_path = ner_json_path
        self.graphml_path = graphml_path
        self.neo = None
        self.nx_graph = None
        if USE_NEO4J:
            try:
                self.neo = Graph(NEO4J_URL, auth=(NEO4J_USER, NEO4J_PASS))
            except Exception as e:
                print("[KG] Neo4j connect failed, switching to JSON/NetworkX:", e)
                self.neo = None
        if not self.neo:
            self._load_networkx_from_json()

    # Load NetworkX graph from ner_results.json when Neo4j is unavailable
    def _load_networkx_from_json(self):
        self.nx_graph = nx.MultiDiGraph()
        if not os.path.exists(self.ner_json_path):
            print("[KG] ner_results.json not found.")
            return
        with open(self.ner_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            pdf_name = item.get("pdf_name")
            for ent in item.get("entities", []):
                name = ent.get("entity")
                label = ent.get("label","Entity")
                if name and not self.nx_graph.has_node(name):
                    self.nx_graph.add_node(name, type=label)
            for link in item.get("entity_table_links", []):
                src = link.get("entity")
                pass
        print("[KG] Loaded NetworkX graph with nodes:", self.nx_graph.number_of_nodes())

    def find_nodes_by_type(self, node_type):
        if self.neo:
            q = f"MATCH (n:{node_type}) RETURN n.name as name, labels(n) as labels LIMIT 100"
            return [r["name"] for r in self.neo.run(q)]
        else:
            return [n for n, d in self.nx_graph.nodes(data=True) if d.get("type")==node_type]

    # Run a Cypher query against Neo4j (raises if Neo4j not configured)
    def run_cypher(self, cypher_query):
        if not self.neo:
            raise RuntimeError("Neo4j not available")
        return self.neo.run(cypher_query).data()

    # Return all material nodes from KG (Neo4j or NetworkX)
    def get_all_material_nodes(self):
        if self.neo:
            return [r["name"] for r in self.neo.run("MATCH (m:Material) RETURN m.name as name")]
        else:
            return [n for n,d in self.nx_graph.nodes(data=True) if d.get("type") in ("Material","material")]

    # Get properties for a given node (Neo4j or NetworkX)
    def get_node_properties(self, node_name):
        if self.neo:
            q = f"MATCH (n) WHERE n.name = '{node_name}' RETURN properties(n) as props LIMIT 1"
            res = self.neo.run(q).data()
            return res[0]["props"] if res else {}
        else:
            return self.nx_graph.nodes.get(node_name, {})
