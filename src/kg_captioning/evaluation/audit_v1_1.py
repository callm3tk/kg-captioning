"""Reviewed text supplements to the v1 projection. Never split unknown compounds."""
import re
from .fact_inventory import inventory
from .preservation_metrics import metrics, ratio, caption_status, REFERENCE


def number_evidence(label, caption):
    head = label.casefold().split()[-1]
    mentions = list(re.finditer(rf"\b{re.escape(head)}\b", caption, re.I))
    if not mentions or head in {"news", "physics", "mathematics", "series", "species", "equipment",
                                "furniture", "rice", "water", "hay", "cheese", "traffic", "grass",
                                "jeans", "trousers", "pants", "shorts", "glasses", "scissors"}:
        return None
    if head in {"men", "women", "people", "children", "feet", "teeth", "mice", "geese", "oxen"}:
        return head
    for match in mentions:
        before, after = caption[:match.start()], caption[match.end():]
        if re.match(r"\s+(are|were|have)\b", after, re.I):
            return head + " " + after.split()[0]
        if re.search(r"\b(two|three|four|many|several|both|these|those|[2-9]|\d{2,})\s+$", before, re.I):
            return before.split()[-1] + " " + head
        if re.match(r"\s+(is|was|has)\b", after, re.I):
            continue
        if head.endswith("s") and not head.endswith(("ss", "us", "is", "ous", "ness")):
            if not re.search(r"\b(a|an|one)\s+$", before, re.I):
                return head
    return None


def audited_inventory(row, modifiers=(), excluded=()):
    caption = row["aggregated_caption"] or ""
    plan = row["selected_facts"]
    items = {f["fact_id"]: f for f in plan["facts"]}
    facts = {f["fact_id"]: f for f in inventory(row) if f["kind"] != "number"}
    labels = {}
    for f in list(facts.values()):
        types = {items[k]["fact_type"] for k in f["sources"]}
        evidence = []
        if f["kind"] != "object" or "entity" in types:
            evidence.append("SELECTED_FACT")
        if f["kind"] == "object" and "relation" in types:
            evidence.append("RELATION_ENDPOINT")
        if any(f["sources"].values()):
            evidence.append("STRUCTURED_KG")
        f.update(evidence_types=evidence, group="A", text_evidence="")
        if f["kind"] == "object":
            sid = f["subject_id"]
            cue = number_evidence(f["subject"], caption)
            if cue:
                key = f"number:{sid}:plural"
                facts[key] = dict(f, fact_id=key, kind="number", predicate="plural", sources={},
                                  evidence_types=["NUMBER_CUE", "CAPTION_EXPLICIT"],
                                  text_evidence=cue, group="B")
    for m in modifiers:
        sid, attr, noun = m["subject_id"], m["attribute"].casefold(), m["noun"]
        parent = facts[f"object:{sid}:exists"]
        phrase = m["phrase"]
        if (not parent["covered"] or phrase.casefold() not in caption.casefold()
                or attr not in phrase.casefold() or noun.casefold() not in phrase.casefold()):
            raise ValueError("Unverified textual supplement")
        tags = ["CAPTION_EXPLICIT"]
        if parent["subject"].casefold() == phrase.casefold():
            tags.append("EMBEDDED_LABEL")
            labels[sid] = noun
            parent["text_evidence"] = phrase
            parent["evidence_types"].extend(t for t in tags if t not in parent["evidence_types"])
        elif parent["subject"].casefold() != noun.casefold():
            raise ValueError("Inconsistent object anchor")
        key = f"attribute:{sid}:{attr}"
        if key in facts:
            fact = facts[key]
            fact["evidence_types"].extend(t for t in tags if t not in fact["evidence_types"])
            fact["text_evidence"] = phrase
        else:
            facts[key] = dict(parent, fact_id=key, kind="attribute", predicate=attr,
                              evidence_types=tags, text_evidence=phrase, sources={}, group="B")
    if set(excluded) - facts.keys():
        raise ValueError("Unknown coverage exclusion")
    for f in facts.values():
        for role in ("subject", "object"):
            sid = f[role + "_id"]
            if sid in labels:
                f["original_" + role] = f[role]
                f[role] = labels[sid]
        if (not f["covered"] or f["fact_id"] in excluded
                or (f["group"] == "B" and f"object:{f['subject_id']}:exists" in excluded)):
            f.update(covered=False, group="C")
    return list(facts.values())


def audited_metrics(groups):
    for group in groups:
        keys = [r["fact_id"] for r in group]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate fact ID")
    result = metrics(groups)
    refs = [[r for r in g if r["kind"] != "new"] for g in groups]
    for source in ("coding_agent", "human_verified"):
        result[source + "_review_coverage"] = ratio(
            (sum(r["source"] == source and r["label"] in REFERENCE for r in g), len(g)) for g in refs)
    result["known_fact_preservation"] = ratio(
        (sum(r["label"] == "PRESERVED" for r in g), sum(r["label"] != "AMBIGUOUS" for r in g))
        for g in refs)
    result["unsupported_claim_caption"] = ratio(
        (int(any(r["label"] == "UNSUPPORTED" for r in g)), 1) for g in groups)
    for name, status in (("confirmed_failure", "FAIL"), ("ambiguous_caption", "AMBIGUOUS")):
        result[name] = ratio((int(caption_status(g) == status), 1) for g in groups)
    return result
