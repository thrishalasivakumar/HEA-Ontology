import json

with open("NER/ner_input.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Take only the first 200 chunks from the loaded data
chunks_to_annotate = data[:200]

# Save these 200 chunks to a new file
with open("NER/ner_200_chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks_to_annotate, f, indent=2, ensure_ascii=False)
print("Saved first 200 chunks to ner_200_chunks.json")
