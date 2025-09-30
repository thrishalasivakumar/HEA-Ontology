import os
from ner.ner_model import MatSciBERTNER
from ner.entity_extractor import EntityExtractor
from ner.linker import link_entities_with_tables  # updated import
from utils.io_utils import load_json, save_json

def main():
    # Load preprocessed chunked JSON
    input_file = "chunked_data_simple.json"
    data = load_json(input_file)

    ner_model = MatSciBERTNER()
    extractor = EntityExtractor()

    all_results = []

    for doc in data:
        print(f"\nProcessing {doc['pdf_name']}...")
        doc_entities = []

        # Run NER on all text chunks
        for chunk in doc["text_chunks"]:
            ner_output = ner_model.extract_entities(chunk)
            entities = extractor.process_ner_output(ner_output)
            entities = extractor.clean_entities(entities)
            doc_entities.extend(entities)

        # Deduplicate entities
        doc_entities = list({e["entity"]: e for e in doc_entities}.values())
        print(f"  - Extracted {len(doc_entities)} entities")

        # Link entities with tables
        links = link_entities_with_tables(doc_entities, doc["table_files"])
        print(f"  - Linked {len(links)} entities with tables")

        # Append results
        all_results.append({
            "pdf_name": doc["pdf_name"],
            "entities": doc_entities,
            "entity_table_links": links
        })

    # Save final JSON results
    os.makedirs("output", exist_ok=True)
    save_json(all_results, "output/ner_results.json")

    print("\n✅ NER + Entity Extraction + Table Linking completed!")
    print("Results saved in output/ner_results.json")

if __name__ == "__main__":
    main()
