import json
import re

# Load the first 200 text chunks from a JSON file for annotation
with open("NER/ner_200_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)


# MATERIALS: Includes general terms, alloy names, and element symbols
MATERIALS = [
    "hea", "heas", "cca", "ccas", "alloy", "alloys",
    "high entropy alloy", "high entropy alloys", "complex concentrated alloy", "complex concentrated alloys",
    "multi-principal element alloy", "multi-principal element alloys", "mpa", "mpes", "mpes alloy", "mpes alloys",
    "FeCrNiCoMn", "AlCoCrFeNi", "AlCoCrFeNiCu", "AlCoCrFeNiMn", "AlCoCrFeNiTi", "AlCoCrFeNiV", "AlCoCrFeNiMo",
    "AlCoCrFeNiNb", "AlCoCrFeNiSi", "AlCoCrFeNiSn", "AlCoCrFeNiZn", "AlCoCrFeNiCuMn", "AlCoCrFeNiCuZn",
    "AlCoCrFeNiCuTi", "AlCoCrFeNiCuV", "AlCoCrFeNiCuMo", "AlCoCrFeNiCuNb", "AlCoCrFeNiCuSi", "AlCoCrFeNiCuSn",
    "AlCoCrFeNiCuZn", "AlCoCrFeNiCuTiV", "AlCoCrFeNiCuTiMo", "AlCoCrFeNiCuTiNb", "AlCoCrFeNiCuTiSi",
    "AlCoCrFeNiCuTiSn", "AlCoCrFeNiCuTiZn", "AlCoCrFeNiCuTiVNb", "AlCoCrFeNiCuTiVMo", "AlCoCrFeNiCuTiVSi",
    "AlCoCrFeNiCuTiVSn", "AlCoCrFeNiCuTiVZn", "AlCoCrFeNiCuTiVNbMo", "AlCoCrFeNiCuTiVNbSi", "AlCoCrFeNiCuTiVNbSn",
    "AlCoCrFeNiCuTiVNbZn", "AlCoCrFeNiCuTiVNbMoSi", "AlCoCrFeNiCuTiVNbMoSn", "AlCoCrFeNiCuTiVNbMoZn",
    "Fe", "Cr", "Ni", "Co", "Mn", "Al", "Ti", "V", "Mo", "Nb", "Si", "Sn", "Zn", "Cu", "Mg", "W", "Ta", "Zr", "Hf", "Re", "Pd", "Pt", "Ag", "Au", "La", "Ce", "Pr", "Nd", "Sm", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"
]

# PROPERTIES: List of material property keywords
PROPERTIES = [
    "hardness", "yield strength", "mechanical properties", "performance", "corrosion resistance", "density", "strength",
    "tensile strength", "fracture toughness", "ductility", "elongation", "modulus", "young's modulus", "shear modulus",
    "compressive strength", "fatigue strength", "creep resistance", "thermal conductivity", "electrical conductivity",
    "magnetic properties", "melting point", "oxidation resistance", "plasticity", "brittleness", "wear resistance",
    "microhardness", "compressive", "shear", "creep", "thermal", "magnetism", "magnetic", "expansion", "oxidation",
    "specific strength", "specific stiffness", "uniaxial loading", "beam bending", "panel bending", "stiffness",
    "room temperature", "elevated temperature", "cost", "fracture-resistant properties", "tensile ductility",
    "mode i fracture toughness", "charpy v-notch impact energy", "fatigue properties", "stress corrosion cracking resistance",
    "tensile elongation", "impact resistance", "machinability", "weldability", "formability", "annealed condition",
    "as-cast microstructure", "oxidation", "passivation", "protective oxide", "environmental attack"
]

# PHASES: List of phase and structure keywords
PHASES = [
    "bcc", "fcc", "hcp", "l12", "b2", "sigma", "amorphous", "liquid", "solid", "phase", "structure", "martensite", "austenite", "perovskite",
    "single-phase", "multi-phase", "solid solution", "intermetallic", "microstructure", "phase field", "phase diagram"
]

# VALUE_REGEX: Regex to match numeric values with units (e.g., 500 MPa, 12.5%, 300K)
VALUE_REGEX = r"\b\d+(\.\d+)?\s*(hv|gpa|mpa|k|j|pa|wt%|at%|mm|nm|um|°c|c|%|ppm|mg|kg|s|ms|us|nm|cm|mm|m|\u00b0c)?\b"

# Use HuggingFace tokenizer for better tokenization (MatSciBERT model)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("m3rg-iitd/matscibert", use_fast=True)

ALLOY_FORMULA_REGEX = re.compile(r"^([A-Z][a-z]?){2,}$")

def annotate_sentence(text):
    """
    Annotate a sentence with NER labels using keyword and regex matching.
    Returns a dict with tokenized text and corresponding labels.
    """
    tokens = tokenizer.tokenize(text)
    labels = ["O"] * len(tokens)

    for i, tok in enumerate(tokens):
        # Lowercase and remove subword prefix for matching
        tok_lc = tok.lower().replace('##', '')
        # Check for VALUE first (numeric with units)
        if re.fullmatch(VALUE_REGEX, tok_lc):
            labels[i] = "VALUE"
            continue
        # Check for PHASE
        if tok_lc in [ph.lower() for ph in PHASES]:
            labels[i] = "PHASE"
            continue
        # Check for PROPERTY
        if tok_lc in [p.lower() for p in PROPERTIES]:
            labels[i] = "PROPERTY"
            continue
        # Check for MATERIAL (by keyword or alloy formula pattern)
        if tok_lc in [m.lower() for m in MATERIALS] or ALLOY_FORMULA_REGEX.match(tok.replace('##', '')):
            labels[i] = "MATERIAL"
            continue

    return {"tokens": tokens, "labels": labels}

# Annotate all loaded chunks and collect results
hf_data = []
for record in chunks:
    text = record["text"]
    annotated = annotate_sentence(text)
    hf_data.append(annotated)

# Save the annotated dataset for later fine-tuning
with open("NER/matscibert_ner_train_auto.json", "w", encoding="utf-8") as f:
    json.dump(hf_data, f, indent=2, ensure_ascii=False)

print("Saved auto-annotated dataset to NER/matscibert_ner_train_auto.json")
