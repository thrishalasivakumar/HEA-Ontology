# LLM_recommender/service.py
import pickle
import json
from pathlib import Path
import networkx as nx
from LLM_recommender.llm_client import load_model, generate_answer

class QARecommenderService:
    # Initialize QA service with model and knowledge graph
    def __init__(self, model_path, kg_path, device="cpu", max_triplets=50):
    # Load Knowledge Graph
        kg_path = Path(kg_path)
        if not kg_path.exists():
            raise FileNotFoundError(f"Knowledge graph not found: {kg_path}")

        # Support multiple KG formats: pickle, graphml/gml/gexf, json/jsonl
        suffix = kg_path.suffix.lower()
        if suffix in ('.pkl', '.pickle'):
            with open(kg_path, "rb") as f:
                self.kg_data = pickle.load(f)
        elif suffix in ('.graphml', '.gml', '.gexf'):

            try:
                self.kg_data = nx.read_graphml(str(kg_path))
            except Exception:
                # fallback: try gpickle
                try:
                    self.kg_data = nx.read_gpickle(str(kg_path))
                except Exception as e:
                    raise RuntimeError(f"Failed to read graph file {kg_path}: {e}")
        elif suffix in ('.json', '.jsonl'):
            # JSON list of triplets 
            with kg_path.open('r', encoding='utf-8') as f:
                text = f.read().strip()
                if not text:
                    self.kg_data = []
                elif text.startswith('['):
                    self.kg_data = json.loads(text)
                else:
                    # JSONL
                    items = []
                    with kg_path.open('r', encoding='utf-8') as fh:
                        for line in fh:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                items.append(json.loads(line))
                            except json.JSONDecodeError:
                                continue
                    self.kg_data = items
        else:
            try:
                with open(kg_path, 'rb') as f:
                    self.kg_data = pickle.load(f)
            except Exception:
                try:
                    self.kg_data = nx.read_graphml(str(kg_path))
                except Exception as e:
                    raise RuntimeError(f"Unknown KG format and failed to load {kg_path}: {e}")

    # Flatten KG as text for context
        self.kg_text = ""
        if isinstance(self.kg_data, (nx.Graph, nx.DiGraph)):
            # If KG is a NetworkX graph
            for i, (u, v, data) in enumerate(self.kg_data.edges(data=True)):
                if i >= max_triplets:
                    break
                pred = data.get("predicate") or data.get("relation") or data.get("label") or "related_to"
                self.kg_text += f"{u} {pred} {v}.\n"
        elif isinstance(self.kg_data, list):
            # If KG is a list of triplets (dicts) or strings
            for triplet in self.kg_data[:max_triplets]:
                if isinstance(triplet, dict):
                    subj = triplet.get('subject') or triplet.get('s') or ''
                    rel = triplet.get('relation') or triplet.get('predicate') or 'related_to'
                    obj = triplet.get('object') or triplet.get('o') or ''
                    self.kg_text += f"{subj} {rel} {obj}.\n"
                else:
                    self.kg_text += f"{triplet}.\n"
        else:
            raise TypeError("KG must be a NetworkX graph or a list of triplets")

        MAX_KG_CHARS = 8000
        if len(self.kg_text) > MAX_KG_CHARS:
            self.kg_text = self.kg_text[-MAX_KG_CHARS:]

    # Load LLaMA model
        self.device = device
        self.model, self.tokenizer = load_model(model_path, device=device)

  
    # Query method
    def answer_query(self, query, max_new_tokens=64):
        prompt = (
            f"Answer the following question using the knowledge from this data:\n"
            f"{self.kg_text}\nQuestion: {query}\nAnswer:"
        )
   
        attempts = 3
        current_max_new = max_new_tokens
        current_kg = self.kg_text

        for attempt in range(attempts):
            try:
                response = generate_answer(
                    self.model,
                    self.tokenizer,
                    prompt.replace(self.kg_text, current_kg),
                    device=self.device,
                    max_new_tokens=current_max_new
                )
                return response
            except ValueError as e:
                msg = str(e)
                if 'context' in msg or 'Requested tokens' in msg or 'Model context error' in msg:
                    current_kg = current_kg[-(len(current_kg) // 2):]
                    current_max_new = max(8, current_max_new // 2)
                    if attempt == attempts - 1:
                        raise
                    continue
                else:
                    raise