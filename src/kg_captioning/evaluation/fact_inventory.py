"""Project selected K1 facts onto atomic, ID-bound claims."""
import re


def plural(label, caption):
    head = label.lower().split()[-1]
    if head in {"jeans", "pants", "glasses", "scissors", "shorts", "trousers"}:
        return False
    if head in {"sheep", "deer", "fish"}:
        return bool(re.search(rf"\b{head} are\b", caption, re.I))
    return head in {"people", "men", "women", "children", "feet", "teeth"} or (
        head.endswith("s") and not head.endswith(("ss", "us", "is")))


def inventory(row):
    plan = row["selected_facts"]
    entities = plan["entities"]
    covered = set(row.get("covered_fact_ids", [])) - set(row.get("uncovered_fact_ids", []))
    provenance = row.get("fact_provenance") or plan.get("fact_provenance") or {}
    caption = row.get("aggregated_caption") or ""
    atoms = {}

    def add(kind, subject, predicate, target=None):
        key = (kind, subject, " ".join(predicate.casefold().split()), target)
        fact = atoms.setdefault(key, dict(
            fact_id=":".join(str(x) for x in key if x is not None),
            kind=kind, subject_id=subject, predicate=predicate, object_id=target,
            subject=entities[str(subject)]["label"],
            object=entities[str(target)]["label"] if target is not None else None,
            sources={}, covered=False))
        fact["sources"][fid] = provenance.get(fid)
        fact["covered"] |= bool(caption.strip()) and fid in covered

    for item in plan["facts"]:
        fid = item["fact_id"]
        obj = item["object_id"]
        ids = [obj]
        if item["fact_type"] == "relation":
            ids.append(item["subject_id"])
            add("relation", item["subject_id"], item["predicate"], obj)
        for entity in ids:
            label = entities[str(entity)]["label"]
            add("object", entity, "exists")
            if plural(label, caption):
                add("number", entity, "plural")
        for attr in item.get("attributes", []):
            add("attribute", obj, attr)
    return list(atoms.values())
