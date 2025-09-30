# linker.py
import os
import json
import pandas as pd
import re
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch
import numpy as np

# -------------------------------
# NER MODEL LOADING
# -------------------------------
class MatSciBERTNER:
    def __init__(self, model_name="materials-bert/ner"):
        print("[INFO] Loading MatSciBERT NER model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name)
        self.nlp = pipeline("ner", model=self.model, tokenizer=self.tokenizer, grouped_entities=True)
        print("[INFO] Model loaded successfully.")

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities from a single text chunk"""
        try:
            entities = self.nlp(text)
            return entities
        except Exception as e:
            print(f"[ERROR] NER extraction failed: {e}")
            return []

# -------------------------------
# UTILITIES
# -------------------------------
def read_table(csv_file: str) -> pd.DataFrame:
    """Safely read CSV table and sanitize data"""
    try:
        df = pd.read_csv(csv_file, dtype=str, keep_default_na=False)
        df = df.applymap(lambda x: str(x).replace('\n', ' ').replace('\r', '').strip())
        return df
    except Exception as e:
        print(f"[ERROR] Error reading {csv_file}: {e}")
        return pd.DataFrame()

def link_entities_with_tables(entities: List[Dict[str, Any]], table_files: List[str]) -> List[Dict[str, Any]]:
    """Link NER entities to table cells"""
    linked = []

    for csv_file in table_files:
        df = read_table(csv_file)
        if df.empty:
            continue

        for entity in entities:
            entity_text = entity.get("word") or entity.get("entity") or ""
            linked_cells = []
            for row_idx, row in df.iterrows():
                for col_idx, cell in enumerate(row):
                    try:
                        # Escape cell text to safely use in regex
                        safe_cell = re.escape(str(cell))
                        if re.search(safe_cell, entity_text, re.IGNORECASE):
                            linked_cells.append({"row": row_idx, "col": col_idx, "cell": cell})
                    except re.error as e:
                        # Skip bad regex
                        continue

            if linked_cells:
                linked.append({
                    "entity": entity_text,
                    "label": entity.get("entity_group", ""),
                    "score": float(entity.get("score", 0)),
                    "linked_cells": linked_cells,
                    "source_table": os.path.basename(csv_file)
                })
    return linked

def save_json(data: Any, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Saved JSON to {path}")

# -------------------------------
# MAIN PROCESSING
# -------------------------------
def process_chunked_json(chunked_json_file: str, output_json_file: str):
    """Process the preprocessed chunked JSON, perform NER and link with tables"""
    print(f"[INFO] Loading chunked data from {chunked_json_file}...")
    with open(chunked_json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    ner_model = MatSciBERTNER()
    all_results = []

    for doc_idx, doc in enumerate(data):
        pdf_name = doc.get("pdf_name")
        print(f"[INFO] Processing {pdf_name} ({doc_idx+1}/{len(data)})")

        text_chunks = doc.get("text_chunks", [])
        table_files = doc.get("table_files", [])

        doc_entities = []
        for chunk_idx, chunk in enumerate(text_chunks):
            print(f"  [INFO] Extracting entities from chunk {chunk_idx+1}/{len(text_chunks)}...")
            entities = ner_model.extract_entities(chunk)
            doc_entities.extend(entities)
        print(f"  [INFO] Extracted {len(doc_entities)} entities from {pdf_name}")

        linked_entities = link_entities_with_tables(doc_entities, table_files)
        print(f"  [INFO] Linked {len(linked_entities)} entities with tables")

        all_results.append({
            "pdf_name": pdf_name,
            "entities": doc_entities,
            "linked_entities": linked_entities
        })

    save_json(all_results, output_json_file)
    print(f"[INFO] Processing complete! Total documents: {len(all_results)}")

# -------------------------------
# ENTRY POINT
# -------------------------------
if __name__ == "__main__":
    CHUNKED_JSON_FILE = "chunked_data_simple.json"
    OUTPUT_JSON_FILE = "output/ner_results.json"

    if not os.path.exists(CHUNKED_JSON_FILE):
        print(f"[ERROR] Chunked JSON file {CHUNKED_JSON_FILE} not found!")
        exit(1)

    process_chunked_json(CHUNKED_JSON_FILE, OUTPUT_JSON_FILE)
