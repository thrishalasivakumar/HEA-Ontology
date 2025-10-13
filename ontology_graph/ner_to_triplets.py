import json
import re
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).parent
NER_RESULTS_PATH = "outputs/ner_results.jsonl"
TRIPLETS_OUT_PATH = Path("outputs/triplets.json")

TRIPLETS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load NER output (supports JSONL or a JSON array)
ner_data = []
if Path(NER_RESULTS_PATH).exists():
    with open(NER_RESULTS_PATH, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            ner_data = json.load(f)
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ner_data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
else:
    raise FileNotFoundError(f"NER results file not found: {NER_RESULTS_PATH}")

triplets = []
# Normalize raw NER material strings to canonical labels
def normalize_entity(raw: str) -> str | None:
    if not raw:
        return None
    s = raw.lower()
    expansions = {
        'cca': 'complex concentrated alloys',
        'ccas': 'complex concentrated alloys',
        'hea': 'high entropy alloys',
        'heas': 'high entropy alloys',
        'cca,': 'complex concentrated alloys',
        'alloy': 'alloys',
        'alloys': 'alloys',
    }

    s = re.sub(r'[^a-z0-9\s]', ' ', s)

    parts = []
    for tok in s.split():
        if tok.isdigit():
            continue
        if tok in expansions:
            parts.append(expansions[tok])
        else:
            tok = re.sub(r'^(of|the|this|that|on|docca|ofcca|thatcca|thisalloy|detectsalloy|arecca)+', '', tok)
            tok = tok.strip()
            if not tok:
                continue

            if 'cca' in tok and 'complex concentrated alloys' not in parts:
                parts.append('complex concentrated alloys')
            elif 'hea' in tok and 'high entropy alloys' not in parts:
                parts.append('high entropy alloys')
            else:
                parts.append(tok)

    seen = set()
    out = []
    for p in parts:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)

    if not out:
        return None

    for canonical in ('complex concentrated alloys', 'high entropy alloys', 'alloys'):
        if canonical in out:
            return canonical

    return ' '.join(out)


for item in ner_data:
    # Create triplets from MATERIAL entities found in each NER record
    pdf_name = item.get('pdf_name')

    materials = []
    for e in item.get('ner_output', []) if isinstance(item.get('ner_output', []), list) else []:
        if e.get('entity_group', '').upper() == 'MATERIAL':
            norm = normalize_entity(e.get('word', ''))
            if norm:
                materials.append(norm)

    seen = set()
    uniq_materials = []
    for m in materials:
        if m in seen:
            continue
        seen.add(m)
        uniq_materials.append(m)

    for a, b in combinations(uniq_materials, 2):
        if len(a.split()) <= len(b.split()):
            subj, obj = a, b
        else:
            subj, obj = b, a

        triplet = {
            'subject': subj,
            'relation': 'related_to',
            'object': obj,
            'source_pdf': pdf_name
        }
        triplets.append(triplet)

with TRIPLETS_OUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(triplets, f, indent=2, ensure_ascii=False)

print(f"Generated {len(triplets)} triplets and saved to {TRIPLETS_OUT_PATH}")