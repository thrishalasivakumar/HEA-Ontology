import json
from collections import defaultdict
import os

# Configuration
ner_file = "outputs/ner_results.jsonl"
# The categories to extract from the NER data
categories = ["MATERIAL", "PROPERTY", "VALUE", "PHASE"]
output_dir = "evaluation/ner_evaluation"
lines_to_process = 50

# Main Script

# Ensure the output directory exists
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Created output directory: '{output_dir}'")

# Initialize a dictionary to store all entities grouped by category
entity_counts = defaultdict(list)

# Check if the input file exists before trying to open it
if not os.path.exists(ner_file):
    print(f"Error: Input file not found at '{ner_file}'")


# Process the specified number of lines from the input file
print(f"Processing the first {lines_to_process} lines from '{ner_file}'...")
with open(ner_file, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= lines_to_process:
            break
        try:
            chunk = json.loads(line)
            ner_output = chunk.get("ner_output", [])
            for entity in ner_output:
                entity_group = entity.get("entity_group", "").upper()
                word = entity.get("word")
                
                # Check if the entity group is one of the target categories
                if entity_group in categories:
                    entity_counts[entity_group].append(word)
        except json.JSONDecodeError:
            print(f"Warning: Could not decode JSON on line {i+1}. Skipping.")
        except Exception as e:
            print(f"An unexpected error occurred on line {i+1}: {e}")


# Write the entities for each category to a separate JSON file
if not entity_counts:
    print("No entities found for the specified categories. No files will be created.")
else:
    for category in categories:
        entities = entity_counts[category]
        
        if not entities:
            print(f"No entities found for category '{category}'. Skipping file creation.")
            continue
            
        output_file_path = os.path.join(output_dir, f"{category.lower()}.json")
        
        output_data = {category: entities}
        
        with open(output_file_path, "w", encoding="utf-8") as jsonfile:
            json.dump(output_data, jsonfile, indent=4, ensure_ascii=False)

        print(f"✓ Successfully saved {len(entities)} entities for '{category}' to '{output_file_path}, count: {len(entities)}'")


print("\nProcessing complete.")
