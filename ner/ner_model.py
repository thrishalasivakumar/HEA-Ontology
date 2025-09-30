import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

class MatSciBERTNER:
    def __init__(self, model_name="m3rg-iitd/matscibert"):
        print(f"Loading MatSciBERT ({model_name})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Using a pretrained NER model (since matscibert itself is MLM)
        self.model = AutoModelForTokenClassification.from_pretrained(
            "Jean-Baptiste/roberta-large-ner-english"
        )
        self.ner_pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple"
        )

    def extract_entities(self, text_chunk):
        """Run NER on one chunk"""
        return self.ner_pipeline(text_chunk)
