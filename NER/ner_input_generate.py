import json

# Load the chunked data from the specified JSON file
with open("../chunked_data_simple.json", "r", encoding="utf-8") as f:
    data = json.load(f)

ner_input = []

# For each record, extract each text chunk and store with metadata
for record in data:
    for i, chunk in enumerate(record["text_chunks"]):
        ner_input.append({
            "pdf_name": record["pdf_name"],  # Name of the source PDF
            "chunk_id": i,                   # Index of the chunk within the PDF
            "text": chunk                    # The actual text chunk
        })

# Save the processed NER input data to a new JSON file
with open("NER/ner_input.json", "w", encoding="utf-8") as f:
    json.dump(ner_input, f, indent=2, ensure_ascii=False)
