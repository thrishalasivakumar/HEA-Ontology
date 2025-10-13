# HEA Ontology / QA Pipeline

This repository contains a lightweight pipeline to extract information from research PDFs, run NER, convert NER output into triplets, build a knowledge graph (KG), and run a local LLaMA-based question-answering service over the KG.

Directory layout (key files)
- `app.py` — interactive QA application that loads the KG and a local GGUF LLaMA model and answers user queries.
- `datapreprocess/` — PDF processing to extract text and table.
- `NER/` and `NER_from_chunks/` — scripts and notebooks used to prepare NER training data and run NER on text chunks.
- `LLM_recommender/` — LLM client, KG client, and QA recommender service that flattens the KG into text and queries a LLaMA model.
- `ontology_graph/` — tools to convert NER outputs into triplets (`ner_to_triplets.py`) and build a NetworkX KG (`build_knowledge_graph.py`).
- `outputs/` — expected runtime outputs (chunked JSON, extracted tables, KG files). Some scripts create this directory at runtime.

High-level pipeline
1. Extract text and tables from PDFs: run `datapreprocess/dataPreprocess.py` to create `outputs/chunked_data.json` and `outputs/extracted_tables/`.
2. Run NER over text chunks (not included as a single-unified script). Put NER output into `outputs/ner_results.jsonl` (one JSON object per line) or `outputs/ner_results.json` (JSON array).
3. Convert NER output into triplets:
	- `python ontology_graph/ner_to_triplets.py` — reads `outputs/ner_results.jsonl` and writes `outputs/triplets.json`.
4. Build the knowledge graph:
	- `python ontology_graph/build_knowledge_graph.py` — reads `outputs/triplets.json` and writes `outputs/hea_knowledge_graph.graphml` and `outputs/hea_knowledge_graph.gpickle`.
5. Run the QA app:
	- Place a compatible GGUF LLaMA model under `LLM_recommender/llm_models/` (example: `llama-2-7b-chat.Q4_K_M.gguf`).
	- Ensure `outputs/hea_knowledge_graph.graphml` exists (produced by step 4) or provide an alternate KG path.
	- Run `python app.py` and ask questions interactively.

Create a virtual environment and install required packages (example):

```

Notes on heavy dependencies
- `tabula-py` requires Java on the host system and the `tabula` command; install Java (JRE/JDK) first.
- `llama_cpp` (llama-cpp-python) requires a compatible GGUF model file and may require compilation or a binary wheel; consult the library docs.

Files you will produce during a run
- `outputs/chunked_data.json` — text chunks extracted from PDFs (by `dataPreprocess.py`).
- `outputs/extracted_tables/` — CSV files of extracted tables.
- `outputs/ner_results.jsonl` — results from NER (one JSON per line).
- `outputs/triplets.json` — triplets generated from NER.
- `outputs/hea_knowledge_graph.graphml` and `outputs/hea_knowledge_graph.gpickle` — the KG in GraphML and gpickle formats.

Quick run example (minimal)

1. Extract from PDFs:

```bash
# from project root
python datapreprocess/dataPreprocess.py
```

2. Run NER on `outputs/chunked_data.json` (see `NER/` for scripts and notebooks). Place results at `outputs/ner_results.jsonl`.

3. Create triplets and KG:

```bash
python ontology_graph/ner_to_triplets.py
python ontology_graph/build_knowledge_graph.py
```

4. Run the QA app (ensure LLaMA model exists at `LLM_recommender/llm_models/`):

```bash
python app.py
```
