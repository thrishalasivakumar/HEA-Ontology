import re

class EntityExtractor:
    def __init__(self):
        pass

    def process_ner_output(self, ner_results):
        """Convert raw NER pipeline output to structured dicts"""
        entities = []
        for ent in ner_results:
            entities.append({
                "entity": ent["word"],
                "label": ent["entity_group"],
                "score": round(ent["score"], 3)
            })
        return entities

    def clean_entities(self, entities):
        """Remove duplicates + cleanup"""
        cleaned = []
        seen = set()
        for ent in entities:
            word = re.sub(r"^##", "", ent["entity"])
            if word.lower() not in seen:
                cleaned.append({
                    "entity": word,
                    "label": ent["label"],
                    "score": ent["score"]
                })
                seen.add(word.lower())
        return cleaned
