"""Serialize covered K1 plan fields only. Original IDs stay outside the prompt."""
import json
import re

from kg_captioning.generation.rule_generator import noun_number, PLURALIA_TANTUM_SINGULAR_MAP
from kg_captioning.generation.template_rules import NORMALIZED_ACTION_MAP, PREP_SURFACE_FIX


def compact(facts):
    return json.dumps(facts, ensure_ascii=False, separators=(",", ":"))


def expressed(phrase, caption):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", caption, re.I))


def serialize(row):
    caption = row["aggregated_caption"]
    plan = row["selected_facts"]
    covered = set(row["covered_fact_ids"]) - set(row["uncovered_fact_ids"])
    if not caption or not caption.strip() or not covered:
        raise ValueError("Missing caption or covered facts")
    selected = [f for f in plan["facts"] if f["fact_id"] in covered]
    if len(selected) != len(covered) or {f["fact_id"] for f in selected} != covered:
        raise ValueError("Missing or duplicate covered fact")
    local, entities, relations = {}, {}, []

    def register(key):
        if key not in local:
            entity = plan["entities"].get(str(key))
            if not entity or not entity.get("label") or not expressed(entity["label"], caption):
                raise ValueError(f"Missing or unrealized endpoint {key}")
            local[key] = f"E{len(local) + 1}"
            entities[local[key]] = [entity["label"]]
        return local[key]

    for fact in selected:
        kind = fact["fact_type"]
        target = fact["object_id"]
        source = row["fact_provenance"].get(fact["fact_id"])
        if not source:
            raise ValueError("Missing K1 provenance")
        if kind == "relation":
            subject, predicate = fact["subject_id"], fact["predicate"]
            if source.get("triple") != [subject, predicate, target]:
                raise ValueError("Inconsistent directed edge")
            # K1 progressive forms and prepositions are retained in the caption.
            forms = {predicate, NORMALIZED_ACTION_MAP.get(predicate, predicate),
                     PREP_SURFACE_FIX.get(predicate, predicate)}
            if not any(expressed(form, caption) for form in forms):
                raise ValueError(f"Unverified predicate {predicate}")
            relations.append([register(subject), predicate, register(target)])
        elif kind in ("entity", "attribute"):
            values = entities[register(target)]
            for attr in fact.get("attributes", []):
                if (attr not in source.get("attributes", []) or not expressed(attr, caption)):
                    raise ValueError(f"Unverified selected attribute {attr}")
                if attr not in values[1:]:
                    values.append(attr)
        else:
            raise ValueError("Unknown K1 fact type")

    # Keep noun forms and avoid interpreting pluralia tantum as counts.
    plural = []
    for ref, (label, *_) in entities.items():
        head = label.casefold().split()[-1]
        if head in PLURALIA_TANTUM_SINGULAR_MAP.values() or head == "glasses":
            continue
        agreement = any(expressed(label + " " + verb, caption) for verb in ("are", "were"))
        if agreement or (head not in {"sheep", "fish", "deer"} and noun_number(label) == "plural"):
            plural.append(ref)
    facts = dict(entities=entities, relationships=relations)
    if plural:
        facts["plural"] = plural
    return dict(image_id=row["image_id"], k1_caption=caption, structured_facts=facts,
                entity_mapping={v: k for k, v in local.items()},
                covered_fact_ids=[f["fact_id"] for f in selected])
